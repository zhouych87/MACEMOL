
"""
MACE-Mol v2: a compact MACE/NequIP-inspired molecular E(3)-equivariant
descriptor.

New in this version
-------------------
* Body-order control via a MACE-style symmetric contraction
  (`correlation` parameter). `correlation=1` recovers the purely linear
  message passing of v1; higher values add explicit many-body terms.
* Choice of radial basis (`radial_basis` parameter): the original
  Gaussian basis or a DimeNet-style Bessel basis.
* Pooling options (`pooling` parameter): sum (extensive, default),
  mean (intensive), gated / attention (learned per-atom weights,
  equivariance-preserving) and norm (per-channel norms of the pooled
  equivariant features, invariant by construction).
* Batches of molecules: pass concatenated Z/coords plus a `batch` index
  tensor (see `MACE_Mol.collate`). Descriptors are pooled per molecule.
* Radius-graph neighbor construction (torch_cluster fast path with a
  chunked brute-force fallback) instead of a dense O(N^2) edge list.
* Optional acceleration:
  - `backend="cueq"` builds the tensor products / linear layers with
    cuEquivariance kernels when `cuequivariance_torch` is installed
    (NVIDIA GPU recommended).
  - `MACE_Mol.torch_compile()` applies torch.compile to the
    compute-heavy interaction blocks. Neighbor-list construction stays
    outside the compiled region because its output shapes are
    data-dependent.

Dependencies
------------
pip install torch e3nn
optional: pip install torch-cluster cuequivariance-torch

Main class
----------
MACE_Mol(
    max_atomic_number=118,
    hidden_irreps="32x0e + 32x1o + 32x2e",
    l_max=2,
    n_radial=8,
    n_layers=3,
    cutoff=5.0,
    radial_hidden=64,
    radial_basis="bessel",  # "gaussian" or "bessel"
    pooling="sum",        # "sum" | "mean" | "gated" | "attention" | "norm"
    correlation=2,        # body order control
    backend="e3nn",       # "e3nn" or "cueq"
)

Input
-----
Z      : LongTensor [N] atomic numbers (concatenated over the batch)
coords : FloatTensor [N, 3], Angstrom
batch  : optional LongTensor [N], molecule index of each atom
         (None -> a single molecule)

Output
------
atomic_features    : [N, hidden_irreps.dim] per-atom equivariant features
molecular_features : [n_molecules, ...] pooled per molecule
    - pooling="norm":   invariant (per-channel norms), regardless of
                        the `invariant` flag
    - invariant=True:   scalar (0e) channels only (other poolings)
    - invariant=False:  full equivariant pooled feature (other poolings)

Body order
----------
Let b_t be the maximum body order of the node features entering
interaction layer t (b_0 = 1 for the element embedding). The aggregated
message M_i = sum_j h_j (x) Y_ij has body order b_t + 1. The order-k
term of the symmetric contraction is a product of k aggregated messages,
i.e. it involves the central atom plus up to k*b_t neighbours:

    b_{t+1} = correlation * b_t + 1     (correlation >= 2)
    b_{t+1} = b_t + 1                   (correlation == 1)

For example, with n_layers=3:
    correlation=1 -> body order 4
    correlation=2 -> body order 15
    correlation=3 -> body order 40

Important
---------
This is a descriptor model, not a complete MACE interatomic potential.
It implements:
  element embedding
  radial basis + cutoff
  spherical harmonics
  equivariant tensor-product message passing
  symmetric contraction (body-order control)
  multiple interaction layers
  per-molecule pooling

The implementation intentionally keeps the architecture compact and
readable. Like the official MACE, the symmetric contraction is
factorized (products over irrep dimensions only, replicated over the
feature multiplicity), so its cost is independent of the channel count;
unlike MACE it does not contract the feature dimension with learned
weights inside the contraction itself. For very large systems use the
optimized implementation in the official MACE package.
"""

import math
import warnings
from contextlib import contextmanager
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from e3nn import o3


@contextmanager
def _tmp_default_dtype(dtype):
    """Temporarily set the global default dtype (torch < 2.6 lacks
    torch.default_dtype as a context manager)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def cosine_cutoff(r: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Smooth cosine cutoff, exactly zero for r >= cutoff."""
    x = r / cutoff
    fc = 0.5 * (torch.cos(math.pi * x) + 1.0)
    return torch.where(r < cutoff, fc, torch.zeros_like(fc))


def segment_softmax(
    logits: torch.Tensor,
    index: torch.Tensor,
    n_segments: int,
) -> torch.Tensor:
    """
    Softmax of `logits` within each segment (numerically stable).

    Parameters
    ----------
    logits : [N] unnormalized scores, one per element.
    index  : [N] segment id of each element (e.g. molecule id).
    n_segments : number of segments.

    Returns
    -------
    weights : [N], softmax-normalized within each segment. Segments
        with no elements are never indexed, so they cannot produce
        NaNs.
    """

    max_per = logits.new_full((n_segments,), float("-inf"))
    max_per.scatter_reduce_(
        0, index, logits, reduce="amax", include_self=True
    )

    exps = (logits - max_per[index]).exp()

    denom = logits.new_zeros(n_segments)
    denom.index_add_(0, index, exps)

    return exps / denom[index]


def radius_graph(
    pos: torch.Tensor,
    cutoff: float,
    batch: Optional[torch.Tensor] = None,
    max_num_neighbors: int = 128,
    chunk_hint: int = 2**23,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Neighbor pairs (edge_dst, edge_src) with |r_src - r_dst| < cutoff.

    Self-interactions and (when `batch` is given) inter-molecular pairs
    are excluded. Edge vectors follow the convention
        r_ij = pos[src] - pos[dst]
    i.e. they point from the central (destination) atom to the
    neighbour (source) atom.

    Uses torch_cluster.radius when available; otherwise falls back to a
    chunked brute-force distance scan (O(N^2) time, bounded memory).
    """

    n = pos.shape[0]
    device = pos.device

    if n == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    # ---------------- fast path: torch_cluster ----------------
    try:
        import torch_cluster  # noqa: F401

        edge_index = torch_cluster.radius(
            pos,
            pos,
            cutoff,
            batch,
            batch,
            max_num_neighbors=max_num_neighbors,
        )
        # edge_index[0] indexes the neighbour set (src),
        # edge_index[1] indexes the centre set (dst).
        dst = edge_index[1].long()
        src = edge_index[0].long()

        # radius(x, x) may return self-pairs; drop them by index
        keep = dst != src
        return dst[keep], src[keep]
    except (ImportError, ModuleNotFoundError):
        pass
    except Exception as e:  # pragma: no cover - unexpected backend error
        warnings.warn(
            f"torch_cluster.radius failed ({e}); using brute force."
        )

    # ---------------- fallback: chunked brute force ----------------
    chunk = max(1, min(n, chunk_hint // max(1, n)))

    dst_list: List[torch.Tensor] = []
    src_list: List[torch.Tensor] = []

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)

        # distances from centres [start, stop) to all atoms
        d = torch.cdist(pos[start:stop], pos)

        mask = (d < cutoff) & (d > 1.0e-8)

        if batch is not None:
            # exclude inter-molecular pairs
            mask = mask & (batch[start:stop, None] == batch[None, :])

        # exclude self-interactions BY INDEX: the matmul code path of
        # torch.cdist (used when the block has > 25 rows) leaves
        # floating-point noise (~1e-3) on the diagonal, which defeats
        # a purely distance-based self-exclusion test
        self_mask = (
            torch.arange(start, stop, device=device)[:, None]
            != torch.arange(n, device=device)[None, :]
        )
        mask = mask & self_mask

        rows, cols = mask.nonzero(as_tuple=True)
        dst_list.append(rows.long() + start)
        src_list.append(cols.long())

    if not dst_list or sum(t.numel() for t in dst_list) == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    return torch.cat(dst_list), torch.cat(src_list)


# ---------------------------------------------------------------------
# cuEquivariance (optional) op factories
# ---------------------------------------------------------------------

def _patch_cueq_torch_compat():
    """
    cuequivariance-torch 0.10 calls
    torch.fx._symbolic_trace.is_fx_symbolic_tracing(), which was only
    added in torch 2.6. On torch 2.5 the equivalent function is
    is_fx_tracing(); provide the alias so the cueq backend runs.
    """

    try:
        import torch.fx._symbolic_trace as _fxst

        if not hasattr(_fxst, "is_fx_symbolic_tracing") and hasattr(
            _fxst, "is_fx_tracing"
        ):
            _fxst.is_fx_symbolic_tracing = _fxst.is_fx_tracing
    except Exception:
        pass


_patch_cueq_torch_compat()


def _fctp(irreps_x, irreps_y, irreps_out, backend: str):
    """FullyConnectedTensorProduct with optional cuEquivariance backend.

    The model generates one weight vector per edge from the radial
    network and passes it to forward(), i.e. external per-edge weights.
    In e3nn terms: shared_weights=False. The cuequivariance op must be
    built the same way (shared_weights=False, internal_weights=False):
    with its default (shared/internal weights) it raises
    "Internal weights are used, weight should be None" at forward.

    The weight_numel of both implementations is identical (one weight
    per allowed path), so radial_to_weights and checkpoints are
    interchangeable between backends.
    """
    if backend == "cueq":
        try:
            import cuequivariance_torch as cuet

            return cuet.FullyConnectedTensorProduct(
                irreps_x,
                irreps_y,
                irreps_out,
                shared_weights=False,
                internal_weights=False,
            )
        except ImportError:
            warnings.warn(
                "cuequivariance_torch is not installed; "
                "falling back to e3nn for tensor products. "
                "Install with: pip install cuequivariance-torch"
            )
        except Exception as e:
            warnings.warn(
                f"cuEquivariance tensor product unavailable ({e}); "
                "falling back to e3nn."
            )
    return o3.FullyConnectedTensorProduct(
        irreps_x,
        irreps_y,
        irreps_out,
        shared_weights=False,
    )


def _equivariant_linear(irreps_in, irreps_out, backend: str):
    """o3.Linear.

    The linear layers intentionally always use e3nn, also with
    backend="cueq": cuet.Linear stores its internal weights with a
    different parameter layout and initializes them with unscaled
    randn, which would break checkpoint compatibility with e3nn-trained
    models and destabilize training. The linear layers are a negligible
    fraction of the compute (the tensor products dominate), so the
    cueq speedup comes from _fctp.
    """
    return o3.Linear(irreps_in, irreps_out)


# ---------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------

class GaussianRadialBasis(nn.Module):
    """
    Gaussian radial basis followed by a small MLP.

    The output dimension is chosen by the tensor-product layer because
    e3nn.FullyConnectedTensorProduct requires one scalar weight per
    allowed tensor-product path.
    """

    def __init__(
        self,
        n_radial: int = 8,
        cutoff: float = 5.0,
        hidden: int = 64,
    ):
        super().__init__()

        self.n_radial = n_radial
        self.cutoff = cutoff

        centers = torch.linspace(
            0.0, cutoff, n_radial
        )
        self.register_buffer("centers", centers)

        # Width chosen so neighboring Gaussians overlap.
        self.sigma = cutoff / max(n_radial - 1, 1) * 0.7

        self.mlp = nn.Sequential(
            nn.Linear(n_radial, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )

    def basis(self, r: torch.Tensor) -> torch.Tensor:
        diff = r[..., None] - self.centers
        x = torch.exp(
            -0.5 * (diff / self.sigma) ** 2
        )
        return x * cosine_cutoff(r, self.cutoff)[..., None]

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        x = self.basis(r)
        return self.mlp(x)


class BesselRadialBasis(nn.Module):
    """
    DimeNet-style Bessel radial basis followed by the same small MLP
    used for the Gaussian basis.

    The basis functions are spherical Bessel functions j_0 evaluated at
    their zeros, scaled to the interval [0, cutoff]:

        b_l(r) = env(r/cutoff) * sin(c_l * r/cutoff),
        c_l = l*pi,   l = 1..n_radial

    with the polynomial envelope from DimeNet (exponent p, default 5)

        env(x) = 1 - (p+1)(p+2)/2 * x^p
                   + p(p+2) * x^(p+1)
                   - p(p+1)/2 * x^(p+2)

    which makes every basis function vanish smoothly at the cutoff.
    Unlike the Gaussian basis, whose coverage decays away from the
    centers, the oscillating Bessel functions cover the whole interval
    [0, cutoff] uniformly, which tends to be advantageous for longer
    cutoffs.

    The frequencies are fixed buffers (the zeros are constants, as in
    the original DimeNet), matching the fixed Gaussian centers.
    """

    def __init__(
        self,
        n_radial: int = 8,
        cutoff: float = 5.0,
        hidden: int = 64,
        envelope_exponent: int = 5,
    ):
        super().__init__()

        self.n_radial = n_radial
        self.cutoff = cutoff
        self.envelope_exponent = envelope_exponent

        # Zeros of sin(x), i.e. of the spherical Bessel function j_0.
        freq = math.pi * torch.arange(
            1, n_radial + 1, dtype=torch.get_default_dtype()
        )
        self.register_buffer("freq", freq)

        self.mlp = nn.Sequential(
            nn.Linear(n_radial, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )

    def basis(self, r: torch.Tensor) -> torch.Tensor:
        x = r[..., None] / self.cutoff

        p = self.envelope_exponent
        env = (
            1.0
            - 0.5 * (p + 1) * (p + 2) * x.pow(p)
            + p * (p + 2) * x.pow(p + 1)
            - 0.5 * p * (p + 1) * x.pow(p + 2)
        )

        return env * torch.sin(self.freq * x)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        x = self.basis(r)
        return self.mlp(x)


def _make_radial_basis(
    name: str,
    n_radial: int,
    cutoff: float,
    hidden: int,
) -> nn.Module:
    """Radial-basis factory shared by all interaction blocks."""

    if name == "gaussian":
        return GaussianRadialBasis(
            n_radial=n_radial,
            cutoff=cutoff,
            hidden=hidden,
        )
    if name == "bessel":
        return BesselRadialBasis(
            n_radial=n_radial,
            cutoff=cutoff,
            hidden=hidden,
        )
    raise ValueError(
        f"radial_basis must be 'gaussian' or 'bessel', got {name!r}"
    )


class SymmetricContraction(nn.Module):
    """
    MACE-style symmetric contraction for body-order control.

    Takes node-level aggregated messages M (body order b) and returns

        C(M) = M + L_2(Sym^2(M)) + ... + L_kappa(Sym^kappa(M))

    where Sym^k(M) is the exchange-symmetrized k-th tensor power of M
    and the L_k are equivariant linear projections. The terms are
    computed iteratively:

        y_1 = M
        y_k = L_k( rt(y_{k-1}, M) ),      k = 2..kappa

    with rt = o3.ReducedTensorProducts("ij=ji", ...), the unique
    equivariant bilinear map whose output is invariant under exchanging
    its two arguments. Because products of aggregated messages raise the
    body order (see the module docstring), `correlation` directly
    controls the many-body character of the descriptor.

    correlation=1 makes this an identity (pure message passing, as in
    the first version of this model).

    Factorized layout
    -----------------
    Like the official MACE, the contraction is factorized: the hidden
    features [N, mul*D] are viewed as mul copies of a single mult-1
    irrep vector of dimension D, the symmetric products act only on the
    D irrep dimensions (replicated over the mul feature copies), and a
    shared equivariant linear projects back. The cost is therefore
    independent of the multiplicity. A naive implementation that builds
    the symmetrized product of the full hidden irreps instead
    materializes a change-of-basis tensor of size
    out_dim x in_dim x in_dim, which becomes gigabytes already for
    mul ~ 32.

    This requires all multiplicities of `irreps` to be equal when
    correlation > 1 (e.g. "32x0e + 32x1o + 32x2e" is fine,
    "32x0e + 16x1o" is not).
    """

    def __init__(
        self,
        irreps,
        correlation: int,
    ):
        super().__init__()

        if correlation < 1:
            raise ValueError("correlation must be >= 1")

        self.irreps = o3.Irreps(irreps)
        self.correlation = correlation

        if correlation == 1:
            self.rt = None
            self.mix = None
            return

        muls = [mul for mul, _ in self.irreps]
        if len(set(muls)) != 1:
            raise ValueError(
                "correlation > 1 requires uniform multiplicities in "
                "hidden_irreps (e.g. '32x0e + 32x1o + 32x2e'); got "
                f"{irreps}"
            )

        self.mul = muls[0]

        # Mult-1 "coupling" irreps: one copy of each angular momentum.
        self.coupling_irreps = o3.Irreps(
            [(1, ir) for _, ir in self.irreps]
        )
        D = self.coupling_irreps.dim

        # Restrict the output to irreps already present; everything else
        # would be projected away by L_k anyway.
        self.rt = o3.ReducedTensorProducts(
            "ij=ji",
            i=self.coupling_irreps,
            filter_ir_out=[ir for _, ir in self.coupling_irreps],
        )
        self.mix = nn.ModuleList(
            o3.Linear(self.rt.irreps_out, self.coupling_irreps)
            for _ in range(correlation - 1)
        )

        # ------------------------------------------------------------------
        # Permutations between the flat e3nn layout [.., mul*D] and the
        # factorized view [.., mul, D]. The flat layout stores, per irrep
        # j, a block of shape [mul, dim_j]; the factorized view gathers,
        # per copy c, all irrep components of copy c.
        # ------------------------------------------------------------------
        d_offsets = []
        off = 0
        for _, ir in self.coupling_irreps:
            d_offsets.append(off)
            off += ir.dim

        flat_to_view = torch.empty(self.mul * D, dtype=torch.long)
        view_to_flat = torch.empty(self.mul * D, dtype=torch.long)

        flat_off = 0
        for j, (m, ir) in enumerate(self.irreps):
            for c in range(m):
                for q in range(ir.dim):
                    view_pos = c * D + d_offsets[j] + q
                    flat_pos = flat_off + c * ir.dim + q
                    view_to_flat[view_pos] = flat_pos
                    flat_to_view[flat_pos] = view_pos
            flat_off += m * ir.dim

        self.register_buffer("view_to_flat", view_to_flat)
        self.register_buffer("flat_to_view", flat_to_view)
        self.D = D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rt is None:
            return x

        leading = x.shape[:-1]

        # [.., mul*D] -> [.., mul, D]
        # view_to_flat maps a view position to the flat position holding
        # the same component, so gathering with it reorders flat -> view.
        xc = x.index_select(-1, self.view_to_flat).view(
            *leading, self.mul, self.D
        )

        out = xc
        y = xc
        for lin in self.mix:
            # rt and lin act on the trailing irrep dims only, so they are
            # applied to each of the mul feature copies in parallel.
            y = lin(self.rt(y, xc))
            out = out + y

        # [.., mul, D] -> [.., mul*D]
        return out.reshape(*leading, self.mul * self.D).index_select(
            -1, self.flat_to_view
        )


class InteractionBlock(nn.Module):
    """
    One equivariant message-passing block with symmetric contraction.

    h_j (x) Y_l(r_ij) -> messages -> aggregate -> contraction -> linear

    Radial features generate the tensor-product path weights. The
    symmetric contraction raises the body order of the aggregated
    message before the final equivariant linear.
    """

    def __init__(
        self,
        irreps_node: o3.Irreps,
        irreps_edge: o3.Irreps,
        irreps_out: o3.Irreps,
        n_radial: int,
        radial_hidden: int,
        cutoff: float,
        correlation: int,
        backend: str = "e3nn",
        radial_basis: str = "gaussian",
    ):
        super().__init__()

        self.irreps_node = o3.Irreps(irreps_node)
        self.irreps_edge = o3.Irreps(irreps_edge)
        self.irreps_out = o3.Irreps(irreps_out)

        # Fully connected tensor product:
        # every symmetry-allowed path gets an independent radial weight.
        self.tp = _fctp(
            self.irreps_node,
            self.irreps_edge,
            self.irreps_out,
            backend,
        )

        self.radial_basis = _make_radial_basis(
            radial_basis,
            n_radial=n_radial,
            cutoff=cutoff,
            hidden=radial_hidden,
        )

        self.radial_to_weights = nn.Sequential(
            nn.Linear(
                radial_hidden,
                radial_hidden,
            ),
            nn.SiLU(),
            nn.Linear(
                radial_hidden,
                self.tp.weight_numel,
            ),
        )

        self.contraction = SymmetricContraction(
            self.irreps_out,
            correlation,
        )

        self.linear = _equivariant_linear(
            self.irreps_out,
            self.irreps_out,
            backend,
        )

        # Do NOT use ordinary LayerNorm here: normalizing/mixing all
        # irrep components together would generally break rotational
        # equivariance. The radial MLP and equivariant Linear below are
        # sufficient for this compact descriptor.

    def forward(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_sh: torch.Tensor,
        edge_r: torch.Tensor,
    ) -> torch.Tensor:

        # Source node features on each edge.
        h_src = h[edge_src]

        # Radial -> tensor-product weights.
        rb = self.radial_basis(edge_r)
        weights = self.radial_to_weights(rb)

        # Equivariant tensor product.
        messages = self.tp(
            h_src,
            edge_sh,
            weights,
        )

        # Aggregate messages onto destination/central atoms.
        out = torch.zeros(
            h.shape[0],
            self.irreps_out.dim,
            device=h.device,
            dtype=h.dtype,
        )

        out.index_add_(0, edge_dst, messages)

        # Raise the body order of the aggregated message.
        out = self.contraction(out)

        out = self.linear(out)

        return out


class MACE_Mol(nn.Module):
    """
    Compact MACE-like molecular equivariant descriptor.

    Parameters
    ----------
    max_atomic_number:
        Maximum atomic number supported by the embedding.

    hidden_irreps:
        Hidden equivariant representation.
        Examples:
            "32x0e + 32x1o + 32x2e"
            "64x0e + 64x1o + 32x2e + 16x3o"

    l_max:
        Maximum angular momentum used for edge spherical harmonics.

    n_radial:
        Number of radial basis functions (Gaussian centers or Bessel
        frequencies).

    n_layers:
        Number of equivariant interaction blocks.

    cutoff:
        Neighbor cutoff in Angstrom.

    radial_hidden:
        Hidden size of radial MLP.

    radial_basis:
        Radial basis used for the edge distances:
        "gaussian" (Gaussian functions centered on [0, cutoff], as in
        the original version) or "bessel" (DimeNet-style spherical
        Bessel functions with a polynomial envelope, covering [0,
        cutoff] uniformly).

    pooling:
        How per-atom features are combined into molecular features:

        "sum"        : plain sum (default). Extensive: the descriptor
                       grows with molecule size, suited to energies.
        "mean"       : sum divided by the number of atoms. Intensive,
                       suited to classification / similarity.
        "gated"      : out = sum_i sigmoid(score(s_i)) * h_i. Learned
                       unnormalized per-atom weights from the scalar
                       (0e) channels; weights are invariant, so the
                       pooled feature stays equivariant.
        "attention"  : out = sum_i softmax_j(score(s_j)) * h_i, with
                       the softmax restricted to the atoms of each
                       molecule. Learned normalized attention weights;
                       also equivariant and largely size-decoupled.
        "norm"       : per-channel norms of the summed equivariant
                       features: each (irrep, channel) pair contributes
                       one invariant scalar (0e channels pass through
                       unchanged). The output is invariant by
                       construction regardless of `invariant`.

        "gated" and "attention" share one score MLP over the scalar
        channels (an `nn.Sequential` registered as `pool_score`).
        Note that for "attention" the final bias of `pool_score`
        receives exactly zero gradient (softmax is invariant to a
        shared shift of the scores); this is expected, not a bug.

    correlation:
        Symmetric-contraction order controlling the body order of the
        descriptor (see module docstring). 1 = pure linear message
        passing; 2 includes explicit 3-body terms; 3 matches the MACE
        default style. Higher values are markedly more expensive.

    backend:
        "e3nn" (portable, CPU/GPU) or "cueq" (cuEquivariance kernels;
        requires `pip install cuequivariance-torch`, NVIDIA GPU
        recommended). Falls back to e3nn when unavailable.

    species_embedding:
        Initial scalar chemical embedding size. It is automatically
        projected into hidden_irreps scalar channels.

    Returns
    -------
    atomic:
        Per-atom equivariant embedding, [N, hidden_irreps.dim].

    molecular:
        Pooled molecular embedding, [n_molecules, ...]. With
        pooling="norm" (or invariant=True for the other poolings) the
        result is invariant; otherwise it is the full equivariant
        feature. With pooling="norm" the output dimension equals the
        total number of channels (sum of multiplicities).

    If invariant=True:
        only scalar (0e) channels are returned (ignored for
        pooling="norm", which is invariant by construction).
    """

    _POOLINGS = ("sum", "mean", "gated", "attention", "norm")

    def __init__(
        self,
        max_atomic_number: int = 118,
        hidden_irreps: str = "32x0e + 32x1o + 32x2e",
        l_max: int = 2,
        n_radial: int = 8,
        n_layers: int = 3,
        cutoff: float = 5.0,
        radial_hidden: int = 64,
        radial_basis: str = "gaussian",
        pooling: str = "sum",
        correlation: int = 2,
        backend: str = "e3nn",
        species_embedding: int = 32,
        n_phys: int = 0,
    ):
        super().__init__()

        if pooling not in self._POOLINGS:
            raise ValueError(
                f"pooling must be one of {self._POOLINGS}, got {pooling!r}"
            )

        self.max_atomic_number = max_atomic_number
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.l_max = l_max
        self.n_radial = n_radial
        self.n_layers = n_layers
        self.cutoff = cutoff
        self.radial_basis = radial_basis
        self.pooling = pooling
        self.correlation = correlation
        self.backend = backend

        # -------------------------------------------------------------
        # Initial chemical embedding
        # -------------------------------------------------------------
        self.species_embedding = nn.Embedding(
            max_atomic_number + 1,
            species_embedding,
        )
        # Extra continuous per-atom features (e.g. OPT3D weights)
        # concatenated to the species embedding before input_linear.
        self.n_phys = n_phys

        # Map chemical embedding into scalar channels of hidden_irreps.
        scalar_irreps = o3.Irreps(
            [
                (mul, ir)
                for mul, ir in self.hidden_irreps
                if ir.l == 0 and ir.p == 1
            ]
        )

        if scalar_irreps.dim == 0:
            raise ValueError(
                "hidden_irreps must contain at least one 0e scalar channel."
            )

        self.scalar_irreps = scalar_irreps

        self.input_linear = nn.Linear(
            species_embedding + n_phys,
            scalar_irreps.dim,
        )

        # Indices of the 0e slots inside hidden_irreps, computed once.
        scalar_indices = []
        offset = 0
        for mul, ir in self.hidden_irreps:
            if ir.l == 0 and ir.p == 1:
                scalar_indices.extend(
                    range(offset, offset + mul)
                )
            offset += mul * ir.dim

        self.register_buffer(
            "scalar_indices",
            torch.tensor(scalar_indices, dtype=torch.long),
        )

        # -------------------------------------------------------------
        # Learned pooling weights ("gated" / "attention")
        # -------------------------------------------------------------

        if pooling in ("gated", "attention"):
            # Scores are computed from the invariant scalar channels,
            # so the resulting per-atom weights are rotation invariant
            # and the weighted sum of equivariant features stays
            # equivariant.
            self.pool_score = nn.Sequential(
                nn.Linear(scalar_irreps.dim, scalar_irreps.dim),
                nn.SiLU(),
                nn.Linear(scalar_irreps.dim, 1),
            )

        # -------------------------------------------------------------
        # Edge irreps = spherical harmonics 0...l_max
        # parity (-1)^l
        # -------------------------------------------------------------
        edge_irreps = []
        for l in range(l_max + 1):
            parity = "e" if l % 2 == 0 else "o"
            edge_irreps.append(f"1x{l}{parity}")

        self.edge_irreps = o3.Irreps(
            " + ".join(edge_irreps)
        )

        # Interaction blocks.
        self.blocks = nn.ModuleList()

        for _ in range(n_layers):
            self.blocks.append(
                InteractionBlock(
                    irreps_node=self.hidden_irreps,
                    irreps_edge=self.edge_irreps,
                    irreps_out=self.hidden_irreps,
                    n_radial=n_radial,
                    radial_hidden=radial_hidden,
                    cutoff=cutoff,
                    correlation=correlation,
                    backend=backend,
                    radial_basis=radial_basis,
                )
            )

        # Gated/nonlinear equivariant activation.
        #
        # For a compact descriptor we use a norm-preserving scalar
        # activation on each irrep channel rather than reproducing the
        # full MACE gate architecture.
        self.post_linear = nn.ModuleList(
            [
                _equivariant_linear(
                    self.hidden_irreps,
                    self.hidden_irreps,
                    backend,
                )
                for _ in range(n_layers)
            ]
        )

    # -----------------------------------------------------------------
    # Batching helper
    # -----------------------------------------------------------------

    @staticmethod
    def collate(
        molecules: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Concatenate a list of molecules for batched evaluation.

        Parameters
        ----------
        molecules:
            list of (Z, coords) pairs, one per molecule.

        Returns
        -------
        (Z, coords, batch):
            concatenated atomic numbers [N], coordinates [N, 3] and the
            molecule index of each atom [N], ready for `forward`.
        """
        if len(molecules) == 0:
            raise ValueError("molecules must be non-empty")

        device = molecules[0][1].device

        Zs, Cs, bs = [], [], []
        for k, (Zk, Ck) in enumerate(molecules):
            Zk = torch.as_tensor(Zk, device=device)
            Ck = torch.as_tensor(Ck, device=device)
            if Ck.ndim != 2 or Ck.shape[1] != 3:
                raise ValueError("coords must have shape [N, 3]")
            Zs.append(Zk.long())
            Cs.append(Ck)
            bs.append(
                torch.full(
                    (Ck.shape[0],),
                    k,
                    dtype=torch.long,
                    device=device,
                )
            )

        return torch.cat(Zs), torch.cat(Cs), torch.cat(bs)

    # -----------------------------------------------------------------
    # Optional acceleration
    # -----------------------------------------------------------------

    def torch_compile(self, **kwargs) -> "MACE_Mol":
        """
        Apply torch.compile to the compute-heavy interaction blocks.

        The neighbor-list construction and pooling stay outside the
        compiled region: their output shapes are data-dependent, so
        compiling them would recompile for every new molecule. The
        blocks themselves only see flat tensors, and `dynamic=True`
        (the default here) lets a single compiled graph serve varying
        numbers of nodes and edges.

        Typical usage on a CUDA machine:
            model.torch_compile()                       # inductor
            model.torch_compile(mode="max-autotune")
        """
        kwargs.setdefault("dynamic", True)
        self.blocks = nn.ModuleList(
            torch.compile(block, **kwargs) for block in self.blocks
        )
        self.post_linear = nn.ModuleList(
            torch.compile(post, **kwargs)
            for post in self.post_linear
        )
        return self

    # -----------------------------------------------------------------
    # Edge spherical harmonics
    # -----------------------------------------------------------------

    def edge_spherical_harmonics(
        self,
        vectors: torch.Tensor,
    ) -> torch.Tensor:

        # e3nn returns concatenated irreps.
        # normalize=True gives Y_l on the unit sphere.
        sh = o3.spherical_harmonics(
            list(range(self.l_max + 1)),
            vectors,
            normalize=True,
            normalization="component",
        )

        return sh

    # -----------------------------------------------------------------
    # Pooling
    # -----------------------------------------------------------------

    def pool_from_atomic(
        self,
        h: torch.Tensor,
        batch: torch.Tensor,
        invariant: bool = False,
        pooling: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Pool per-atom features h [N, dim] into molecular features.

        Exposed separately from `forward` so that several pooling modes
        can be derived from a single forward pass: the pooling choice
        does not affect the message passing, so h can be computed once
        and pooled in every way afterwards.

        See the class docstring for the meaning of each pooling mode.
        """

        if pooling is None:
            pooling = self.pooling
        elif pooling not in self._POOLINGS:
            raise ValueError(
                f"pooling must be one of {self._POOLINGS}, got {pooling!r}"
            )
        elif pooling in ("gated", "attention") and not hasattr(
            self, "pool_score"
        ):
            raise ValueError(
                f"pooling={pooling!r} requires the model to be built "
                "with that pooling (learned pool_score weights)."
            )

        n_molecules = int(batch.max().item()) + 1

        if pooling == "norm":
            # Norm of the pooled equivariant features. The plain sum is
            # equivariant, and the norm over each irrep's (2l+1)
            # components is invariant, so the result is invariant by
            # construction and `invariant` is not applicable.
            pooled = torch.zeros(
                n_molecules,
                self.hidden_irreps.dim,
                device=h.device,
                dtype=h.dtype,
            )
            pooled.index_add_(0, batch, h)

            blocks = []
            offset = 0
            for mul, ir in self.hidden_irreps:
                part = pooled[
                    :, offset : offset + mul * ir.dim
                ].view(n_molecules, mul, ir.dim)
                if ir.l == 0:
                    blocks.append(part.squeeze(-1))
                else:
                    blocks.append(part.norm(dim=-1))
                offset += mul * ir.dim

            return torch.cat(blocks, dim=-1)

        if pooling == "mean":
            counts = torch.bincount(
                batch, minlength=n_molecules
            ).to(h.dtype)
            weights = 1.0 / counts.clamp(min=1)
            weighted = h * weights[batch, None]
        elif pooling in ("gated", "attention"):
            scores = self.pool_score(
                h[:, self.scalar_indices]
            ).squeeze(-1)
            if pooling == "gated":
                weights = torch.sigmoid(scores)
            else:
                weights = segment_softmax(
                    scores, batch, n_molecules
                )
            weighted = h * weights[:, None]
        else:  # "sum"
            weighted = h

        molecular = torch.zeros(
            n_molecules,
            self.hidden_irreps.dim,
            device=h.device,
            dtype=h.dtype,
        )
        molecular.index_add_(0, batch, weighted)

        if invariant:
            return molecular[:, self.scalar_indices]

        return molecular

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        Z: torch.Tensor,
        coords: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        atom_phys: Optional[torch.Tensor] = None,
        invariant: bool = False,
        return_atomic: bool = True,
        pooling: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        Z:
            [N] atomic numbers (all molecules concatenated).

        coords:
            [N, 3].

        batch:
            [N] molecule index of each atom. None -> single molecule.

        atom_phys:
            [N, n_phys] continuous per-atom features (required when
            the model was built with n_phys>0, rejected otherwise).

        invariant:
            If True, return only 0e scalar molecular features
            (ignored for pooling="norm").

        return_atomic:
            If True, also return per-atom features.

        pooling:
            Override the pooling mode chosen at construction time.
            "sum", "mean" and "norm" are stateless and can always be
            requested; "gated" and "attention" require the model to
            have been built with that pooling (they own the learned
            `pool_score` weights). None -> use self.pooling.
        """

        if pooling is None:
            pooling = self.pooling
        elif pooling not in self._POOLINGS:
            raise ValueError(
                f"pooling must be one of {self._POOLINGS}, got {pooling!r}"
            )
        elif pooling in ("gated", "attention") and not hasattr(
            self, "pool_score"
        ):
            raise ValueError(
                f"pooling={pooling!r} requires the model to be built "
                "with that pooling (learned pool_score weights)."
            )

        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(
                "coords must have shape [N, 3]"
            )

        if Z.ndim != 1 or Z.shape[0] != coords.shape[0]:
            raise ValueError(
                "Z must have shape [N] and match coords"
            )

        if Z.max() > self.max_atomic_number:
            raise ValueError(
                f"Atomic number {int(Z.max())} exceeds "
                f"max_atomic_number={self.max_atomic_number}"
            )

        Z = Z.long()
        n = coords.shape[0]

        if batch is None:
            batch = torch.zeros(
                n, dtype=torch.long, device=coords.device
            )
        else:
            batch = batch.long()
            if batch.shape[0] != n:
                raise ValueError(
                    "batch must have shape [N] and match coords"
                )

        # -------------------------------------------------------------
        # Initial node features
        # -------------------------------------------------------------

        species = self.species_embedding(Z)
        if self.n_phys:
            if atom_phys is None:
                raise ValueError(
                    f"model built with n_phys={self.n_phys}; forward "
                    "requires atom_phys with shape [N, n_phys]"
                )
            if (atom_phys.ndim != 2
                    or atom_phys.shape[0] != n
                    or atom_phys.shape[1] != self.n_phys):
                raise ValueError(
                    f"atom_phys must have shape [{n}, {self.n_phys}], "
                    f"got {tuple(atom_phys.shape)}"
                )
            species = torch.cat(
                [species, atom_phys.to(species.dtype)], dim=-1
            )
        elif atom_phys is not None:
            raise ValueError(
                "atom_phys passed but the model was built with n_phys=0"
            )
        scalar_features = self.input_linear(species)

        h = torch.zeros(
            n,
            self.hidden_irreps.dim,
            device=coords.device,
            dtype=coords.dtype,
        )

        # Put initial chemical information into the actual 0e slots,
        # rather than assuming that all scalar irreps are first.
        h[:, self.scalar_indices] = scalar_features

        # -------------------------------------------------------------
        # Neighbor graph (kept outside any compiled region)
        # -------------------------------------------------------------

        edge_dst, edge_src = radius_graph(
            coords, self.cutoff, batch
        )

        # r_ij = r_src - r_dst
        vectors = coords[edge_src] - coords[edge_dst]
        distances = torch.linalg.norm(vectors, dim=-1)

        edge_sh = self.edge_spherical_harmonics(vectors)

        # -------------------------------------------------------------
        # Equivariant message passing
        # -------------------------------------------------------------

        for block, post in zip(
            self.blocks,
            self.post_linear,
        ):

            message = block(
                h,
                edge_src,
                edge_dst,
                edge_sh,
                distances,
            )

            # Residual connection.
            h = h + post(message)

        # -------------------------------------------------------------
        # Molecular pooling (per molecule)
        # -------------------------------------------------------------

        molecular_out = self.pool_from_atomic(
            h, batch, invariant=invariant, pooling=pooling
        )

        if return_atomic:
            return h, molecular_out

        return molecular_out


# ---------------------------------------------------------------------
# Rotation utilities for testing
# ---------------------------------------------------------------------

def random_rotation(
    device=None,
    dtype=torch.float64,
):
    """Generate a random proper rotation matrix."""

    A = torch.randn(
        3, 3,
        device=device,
        dtype=dtype,
    )

    Q, R = torch.linalg.qr(A)

    # Make determinant +1.
    if torch.det(Q) < 0:
        Q[:, 0] *= -1.0

    return Q


@torch.no_grad()
def equivariance_test():
    """
    Stronger numerical test for the full pooled equivariant descriptor.

    For a rotation R and row-vector storage convention
        x' = x @ R.T
    e3nn's irreps representation should satisfy
        h' = D(R) h
    in column-vector convention, i.e. for row-stored features
        h'_row = h_row @ D(R).T.

    The scalar (0e) channels are additionally checked to be invariant.
    """

    torch.manual_seed(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build in float64 from the start so the CG coefficients of the
    # symmetric contraction are computed in double precision.
    with _tmp_default_dtype(torch.float64):
        model = MACE_Mol(
            hidden_irreps="8x0e + 8x1o + 8x2e",
            l_max=2,
            n_radial=8,
            n_layers=2,
            cutoff=5.0,
            radial_hidden=32,
            correlation=3,
        ).to(device=device)

    Z = torch.tensor(
        [6, 6, 8, 7, 1, 1, 1, 1, 1],
        device=device,
    )

    coords = torch.tensor(
        [
            [0.00, 0.00, 0.00],
            [1.40, 0.00, 0.00],
            [2.10, 1.10, 0.00],
            [-0.40, 0.90, 0.10],
            [-0.50, -0.80, 0.00],
            [0.00, 1.80, 0.20],
            [1.90, -0.80, 0.10],
            [2.80, 1.00, 0.30],
            [-1.20, 0.80, -0.10],
        ],
        device=device,
        dtype=torch.float64,
    )

    atomic, molecular = model(
        Z, coords, invariant=False, return_atomic=True
    )

    R = random_rotation(device=device, dtype=torch.float64)
    coords_rot = coords @ R.T

    atomic_rot, molecular_rot = model(
        Z, coords_rot, invariant=False, return_atomic=True
    )

    D = model.hidden_irreps.D_from_matrix(R)

    expected_atomic = atomic @ D.T
    expected_molecular = molecular @ D.T

    err_atomic = (
        (atomic_rot - expected_atomic).abs().max().item()
    )
    err_molecular = (
        (molecular_rot - expected_molecular).abs().max().item()
    )

    scalar0 = model(
        Z, coords, invariant=True, return_atomic=False
    )
    scalar1 = model(
        Z, coords_rot, invariant=True, return_atomic=False
    )
    err_scalar = (
        (scalar0 - scalar1).abs().max().item()
    )

    print(f"device                  : {device}")
    print(f"atomic equivariance err : {err_atomic:.3e}")
    print(f"molecular equiv. err    : {err_molecular:.3e}")
    print(f"scalar invariant err    : {err_scalar:.3e}")

    return {
        "atomic_equivariance_error": err_atomic,
        "molecular_equivariance_error": err_molecular,
        "scalar_invariant_error": err_scalar,
    }


@torch.no_grad()
def descriptor_test():
    """
    Basic numerical test.

    The molecular equivariant descriptor should transform according
    to its e3nn irreps. The scalar invariant part should remain unchanged.

    This test mainly checks:
      translation invariance
      scalar rotational invariance
      no NaNs
    """

    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MACE_Mol(
        hidden_irreps="32x0e + 32x1o + 32x2e",
        l_max=2,
        n_radial=8,
        n_layers=3,
        cutoff=5.0,
        radial_hidden=64,
        correlation=2,
    ).to(device)

    Z = torch.tensor(
        [6, 6, 8, 1, 1, 1, 1, 1],
        device=device,
    )

    coords = torch.tensor(
        [
            [0.000, 0.000, 0.000],
            [1.400, 0.000, 0.000],
            [2.100, 1.100, 0.000],
            [-0.500, 0.900, 0.000],
            [-0.500, -0.900, 0.000],
            [1.900, -0.800, 0.000],
            [1.900, 0.800, 0.000],
            [2.900, 1.100, 0.000],
        ],
        device=device,
        dtype=torch.float32,
    )

    # Original scalar descriptor.
    _, d0 = model(
        Z,
        coords,
        invariant=True,
    )

    # Translation.
    translation = torch.tensor(
        [10.0, -4.0, 3.0],
        device=device,
        dtype=coords.dtype,
    )

    _, d_trans = model(
        Z,
        coords + translation,
        invariant=True,
    )

    err_translation = (
        (d0 - d_trans).abs().max().item()
    )

    # Rotation.
    R = random_rotation(
        device=device,
        dtype=coords.dtype,
    )

    coords_rot = coords @ R.T

    _, d_rot = model(
        Z,
        coords_rot,
        invariant=True,
    )

    err_rotation = (
        (d0 - d_rot).abs().max().item()
    )

    print(
        f"device              : {device}"
    )
    print(
        f"translation error   : {err_translation:.3e}"
    )
    print(
        f"scalar rotation err : {err_rotation:.3e}"
    )

    return {
        "translation_error": err_translation,
        "rotation_error": err_rotation,
    }


@torch.no_grad()
def batch_consistency_test():
    """
    Batched descriptors must match descriptors computed molecule by
    molecule (edges never cross molecules, pooling is per molecule).
    """

    torch.manual_seed(2)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with _tmp_default_dtype(torch.float64):
        model = MACE_Mol(
            hidden_irreps="8x0e + 8x1o + 8x2e",
            l_max=2,
            n_radial=8,
            n_layers=2,
            cutoff=5.0,
            radial_hidden=32,
            correlation=2,
        ).to(device=device)

    molecules = [
        (
            torch.tensor([6, 6, 8, 7, 1, 1, 1, 1, 1]),
            torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [1.40, 0.00, 0.00],
                    [2.10, 1.10, 0.00],
                    [-0.40, 0.90, 0.10],
                    [-0.50, -0.80, 0.00],
                    [0.00, 1.80, 0.20],
                    [1.90, -0.80, 0.10],
                    [2.80, 1.00, 0.30],
                    [-1.20, 0.80, -0.10],
                ],
                dtype=torch.float64,
            ),
        ),
        (
            torch.tensor([8, 1, 1]),
            torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [0.96, 0.00, 0.00],
                    [-0.24, 0.93, 0.00],
                ],
                dtype=torch.float64,
            ),
        ),
        (
            torch.tensor([6, 1, 1, 1, 1]),
            torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [0.63, 0.63, 0.63],
                    [-0.63, -0.63, 0.63],
                    [0.63, -0.63, -0.63],
                    [-0.63, 0.63, -0.63],
                ],
                dtype=torch.float64,
            ),
        ),
    ]

    # One molecule at a time.
    single = []
    for Zk, Ck in molecules:
        dk = model(
            Zk.to(device), Ck.to(device), invariant=True,
            return_atomic=False,
        )
        single.append(dk[0])
    single = torch.stack(single)

    # All molecules at once.
    Z, coords, batch = MACE_Mol.collate(molecules)
    batched = model(
        Z.to(device),
        coords.to(device),
        batch=batch.to(device),
        invariant=True,
        return_atomic=False,
    )

    err = (single - batched).abs().max().item()

    print(f"batched molecules       : {len(molecules)}")
    print(f"batch consistency err   : {err:.3e}")

    return {"batch_consistency_error": err}


@torch.no_grad()
def body_order_test():
    """
    Show the effect of the `correlation` parameter.

    Increasing correlation adds explicit many-body terms, so the
    descriptors of the same molecule change, and the parameter count
    and effective body order grow according to
        b_{t+1} = correlation * b_t + 1,  b_0 = 1.
    """

    torch.manual_seed(3)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    Z = torch.tensor(
        [6, 6, 8, 1, 1, 1, 1, 1],
        device=device,
    )
    coords = torch.randn(8, 3, device=device) * 1.5

    n_layers = 3

    descriptors = {}
    n_params = {}

    for correlation in [1, 2, 3]:
        model = MACE_Mol(
            hidden_irreps="16x0e + 16x1o + 16x2e",
            l_max=2,
            n_radial=8,
            n_layers=n_layers,
            cutoff=5.0,
            radial_hidden=32,
            correlation=correlation,
        ).to(device)

        d = model(Z, coords, invariant=True, return_atomic=False)
        descriptors[correlation] = d[0]
        n_params[correlation] = sum(
            p.numel() for p in model.parameters()
        )

        # Effective maximum body order after n_layers layers.
        if correlation == 1:
            body_order = n_layers + 1
        else:
            body_order = 1
            for _ in range(n_layers):
                body_order = correlation * body_order + 1

        print(
            f"correlation={correlation}: "
            f"max body order {body_order:3d}, "
            f"params {n_params[correlation]:8d}, "
            f"|descriptor| {descriptors[correlation].norm():.3f}"
        )

    # Distinct descriptors for distinct body orders.
    d12 = (descriptors[1] - descriptors[2]).norm().item()
    d23 = (descriptors[2] - descriptors[3]).norm().item()

    print(f"|d(correlation=1) - d(correlation=2)| : {d12:.3f}")
    print(f"|d(correlation=2) - d(correlation=3)| : {d23:.3f}")

    return {
        "d_12": d12,
        "d_23": d23,
    }


@torch.no_grad()
def compile_smoke_test():
    """
    Try to torch.compile the interaction blocks and verify that the
    compiled model reproduces the eager result.

    Falls back through inductor -> aot_eager -> skip, so the test is
    informative on any platform (e.g. CPU-only Windows where inductor
    may be unavailable).
    """

    torch.manual_seed(4)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MACE_Mol(
        hidden_irreps="8x0e + 8x1o + 8x2e",
        l_max=2,
        n_radial=8,
        n_layers=2,
        cutoff=5.0,
        radial_hidden=32,
        correlation=2,
    ).to(device)

    Z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1], device=device)
    coords = torch.randn(8, 3, device=device)

    ref = model(Z, coords, invariant=True, return_atomic=False)

    attempted = []

    for backend in ["inductor", "aot_eager"]:
        try:
            fresh = MACE_Mol(
                hidden_irreps="8x0e + 8x1o + 8x2e",
                l_max=2,
                n_radial=8,
                n_layers=2,
                cutoff=5.0,
                radial_hidden=32,
                correlation=2,
            ).to(device)
            fresh.load_state_dict(model.state_dict())
            fresh.torch_compile(backend=backend)
            out = fresh(Z, coords, invariant=True, return_atomic=False)
            err = (ref - out).abs().max().item()
            print(f"torch.compile backend={backend:9s}: err {err:.3e}")
            attempted.append(backend)
            break
        except Exception as e:
            msg = str(e).splitlines()[0][:70]
            print(f"torch.compile backend={backend:9s}: unavailable ({msg})")

    if not attempted:
        print("torch.compile: not available on this platform")

    return {"compiled_backends": attempted}


@torch.no_grad()
def backend_availability_test():
    """Report which optional acceleration backends are importable."""

    info = {}

    try:
        import torch_cluster  # noqa: F401

        info["torch_cluster"] = "available (fast radius graph)"
    except ImportError:
        info["torch_cluster"] = (
            "not installed (using chunked brute-force radius graph)"
        )

    try:
        import cuequivariance_torch  # noqa: F401

        info["cuequivariance"] = (
            "available (backend='cueq' enabled)"
        )
    except ImportError:
        info["cuequivariance"] = (
            "not installed (backend='e3nn' only; "
            "pip install cuequivariance-torch for GPU kernels)"
        )

    for k, v in info.items():
        print(f"{k:16s}: {v}")

    return info


@torch.no_grad()
def radial_basis_test():
    """
    Both radial bases ("gaussian" and "bessel") must produce valid
    descriptors: finite, translation invariant, rotation invariant,
    and equivariant in the full irreps sense.
    """

    torch.manual_seed(6)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    Z = torch.tensor(
        [6, 6, 8, 1, 1, 1, 1, 1],
        device=device,
    )
    coords = torch.tensor(
        [
            [0.000, 0.000, 0.000],
            [1.400, 0.000, 0.000],
            [2.100, 1.100, 0.000],
            [-0.500, 0.900, 0.000],
            [-0.500, -0.900, 0.000],
            [1.900, -0.800, 0.000],
            [1.900, 0.800, 0.000],
            [2.900, 1.100, 0.000],
        ],
        device=device,
        dtype=torch.float64,
    )

    R = random_rotation(device=device, dtype=torch.float64)

    results = {}

    for name in ["gaussian", "bessel"]:
        with _tmp_default_dtype(torch.float64):
            model = MACE_Mol(
                hidden_irreps="8x0e + 8x1o + 8x2e",
                l_max=2,
                n_radial=8,
                n_layers=2,
                cutoff=5.0,
                radial_hidden=32,
                radial_basis=name,
                correlation=2,
            ).to(device=device)

        # Check the basis functions directly: finite and vanishing at
        # the cutoff (both bases switch off exactly at r = cutoff).
        r = torch.linspace(0.0, model.cutoff, 200, device=device)
        b = model.blocks[0].radial_basis.basis(r)
        assert torch.isfinite(b).all()
        assert b[-1].abs().max().item() < 1.0e-6  # zero at the cutoff

        atomic, molecular = model(
            Z, coords, invariant=False, return_atomic=True
        )
        atomic_rot, molecular_rot = model(
            Z, coords @ R.T, invariant=False, return_atomic=True
        )
        D = model.hidden_irreps.D_from_matrix(R)

        err = {
            "equivariance": (
                (molecular_rot - molecular @ D.T).abs().max().item()
            ),
            "translation": (
                (molecular - model(
                    Z, coords + 10.0, invariant=False,
                    return_atomic=False,
                )).abs().max().item()
            ),
            "rotation_invariant": (
                (model(Z, coords, invariant=True, return_atomic=False)
                 - model(
                     Z, coords @ R.T, invariant=True, return_atomic=False
                 )).abs().max().item()
            ),
            "finite": bool(
                torch.isfinite(atomic).all()
                and torch.isfinite(molecular).all()
            ),
        }

        # e3nn keeps some internal constants in float32, so even in
        # float64 the equivariance error bottoms out around 1e-6.
        assert err["equivariance"] < 1.0e-5
        assert err["translation"] < 1.0e-5
        assert err["rotation_invariant"] < 1.0e-5
        assert err["finite"]

        results[name] = err

        print(
            f"radial_basis={name:8s}: "
            f"equivariance err {err['equivariance']:.3e}, "
            f"translation err {err['translation']:.3e}, "
            f"scalar rotation err {err['rotation_invariant']:.3e}"
        )

    return results


@torch.no_grad()
def pooling_test():
    """
    Verify every pooling mode on a small molecular batch:

    * finite outputs,
    * batched results identical to molecule-by-molecule evaluation
      (pooling weights never mix molecules),
    * correct transformation behaviour under rotation:
      sum/mean/gated/attention equivariant, norm invariant,
    * mean = sum / N, attention weights normalized within molecules.
    """

    torch.manual_seed(7)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    molecules = [
        (
            torch.tensor([6, 6, 8, 7, 1, 1, 1, 1, 1]),
            torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [1.40, 0.00, 0.00],
                    [2.10, 1.10, 0.00],
                    [-0.40, 0.90, 0.10],
                    [-0.50, -0.80, 0.00],
                    [0.00, 1.80, 0.20],
                    [1.90, -0.80, 0.10],
                    [2.80, 1.00, 0.30],
                    [-1.20, 0.80, -0.10],
                ],
                dtype=torch.float64,
            ),
        ),
        (
            torch.tensor([8, 1, 1]),
            torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [0.96, 0.00, 0.00],
                    [-0.24, 0.93, 0.00],
                ],
                dtype=torch.float64,
            ),
        ),
    ]

    Z, coords, batch = MACE_Mol.collate(molecules)
    Z, coords, batch = Z.to(device), coords.to(device), batch.to(device)

    R = random_rotation(device=device, dtype=torch.float64)
    D = None

    def build(pooling):
        with _tmp_default_dtype(torch.float64):
            m = MACE_Mol(
                hidden_irreps="8x0e + 8x1o + 8x2e",
                l_max=2,
                n_radial=8,
                n_layers=2,
                cutoff=5.0,
                radial_hidden=32,
                correlation=2,
                pooling=pooling,
            ).to(device)
        return m

    equivariant_poolings = ["sum", "mean", "gated", "attention"]

    for pooling in equivariant_poolings + ["norm"]:
        model = build(pooling)

        batched = model(
            Z, coords, batch=batch, invariant=False, return_atomic=False
        )

        # molecule-by-molecule
        single = torch.cat(
            [
                model(
                    Zk.to(device),
                    Ck.to(device),
                    invariant=False,
                    return_atomic=False,
                )
                for Zk, Ck in molecules
            ]
        )

        err_batch = (batched - single).abs().max().item()

        # rotation behaviour
        rotated = model(
            Z,
            coords @ R.T,
            batch=batch,
            invariant=False,
            return_atomic=False,
        )

        if pooling in equivariant_poolings:
            D = model.hidden_irreps.D_from_matrix(R)
            err_rot = (rotated - batched @ D.T).abs().max().item()
            behaviour = "equivariant"
        else:  # norm
            err_rot = (rotated - batched).abs().max().item()
            behaviour = "invariant"

        assert torch.isfinite(batched).all()
        assert err_batch < 1.0e-10
        assert err_rot < 1.0e-5

        line = (
            f"pooling={pooling:9s}: batch err {err_batch:.2e}, "
            f"rotation err {err_rot:.2e} ({behaviour})"
        )

        if pooling == "mean":
            # mean must equal sum / N per molecule
            sums = model(
                Z, coords, batch=batch,
                invariant=False, return_atomic=False, pooling="sum",
            )
            counts = torch.bincount(
                batch, minlength=batched.shape[0]
            ).to(batched.dtype)
            err_mean = (
                batched - sums / counts[:, None]
            ).abs().max().item()
            assert err_mean < 1.0e-12
            line += f", mean=sum/N err {err_mean:.2e}"

        if pooling == "attention":
            # weights must sum to one within each molecule: the pooled
            # feature of a single-atom molecule equals that atom's h.
            one = build("attention")
            Z1 = torch.tensor([6], device=device)
            c1 = torch.zeros(1, 3, dtype=torch.float64, device=device)
            h1, m1 = one(Z1, c1, invariant=False)
            err_att = (m1[0] - h1[0]).abs().max().item()
            assert err_att < 1.0e-12
            line += f", single-atom weight=1 err {err_att:.2e}"

        print(line)

    # norm output dimension = total number of channels
    model = build("norm")
    out = model(Z, coords, batch=batch, return_atomic=False)
    assert out.shape[1] == sum(
        mul for mul, _ in model.hidden_irreps
    )

    # invalid pooling rejected
    try:
        MACE_Mol(pooling="max")
        raise RuntimeError("should have raised")
    except ValueError:
        print("invalid pooling correctly rejected")

    # stateless override works, learned override without weights fails
    m = build("sum")
    m(Z, coords, return_atomic=False, pooling="mean")
    try:
        m(Z, coords, return_atomic=False, pooling="attention")
        raise RuntimeError("should have raised")
    except ValueError:
        print("attention override without learned weights correctly "
              "rejected")

    return {"status": "ok"}


if __name__ == "__main__":
    descriptor_test()
    print()
    equivariance_test()
    print()
    batch_consistency_test()
    print()
    body_order_test()
    print()
    pooling_test()
    print()
    radial_basis_test()
    print()
    compile_smoke_test()
    print()
    backend_availability_test()
