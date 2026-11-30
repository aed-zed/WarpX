/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "VoltageClamp.H"

#include "BoundaryConditions/PEC_Insulator.H"
#include "BoundaryConditions/WarpX_PEC.H"
#include "EmbeddedBoundary/Enabled.H"
#include "FieldSolver/ElectrostaticSolvers/ElectrostaticSolver.H"
#include "FieldSolver/FiniteDifferenceSolver/FiniteDifferenceSolver.H"
#include "Fields.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/TextMsg.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"
#include "WarpX.H"

#include <ablastr/fields/MLMGOptions.H>
#include <ablastr/fields/MultiFabRegister.H>

#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Reduce.H>
#include <AMReX_iMultiFab.H>
#ifdef AMREX_USE_EB
#   include <AMReX_EB2.H>
#   include <AMReX_EB2_IF_AllRegular.H>
#   include <AMReX_EBFabFactory.H>
#   include <AMReX_MLEBNodeFDLaplacian.H>
#endif
#include <AMReX_MLMG.H>

#include <array>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <utility>
#include <vector>

using namespace amrex::literals;

// RZ builds with embedded boundaries only; the Python bindings are guarded the same way
#if defined(WARPX_DIM_RZ) && defined(AMREX_USE_EB)

namespace warpx::embedded_boundary::voltage_clamp
{

std::string EFieldName (int k)
{
    return k < 0 ? "voltage_clamp_E_grounded" : "voltage_clamp_E_" + std::to_string(k);
}

namespace
{
    constexpr int lev = 0;

    std::string PhiName (int k)
    {
        return k < 0 ? "voltage_clamp_phi_grounded" : "voltage_clamp_phi_" + std::to_string(k);
    }
    std::string WeightName (int k) { return "voltage_clamp_weight_" + std::to_string(k); }
    // Node measures (volume x owner mask) for Gauss and deposition integrals
    char const* const gauss_measure = "voltage_clamp_measure_gauss";
    char const* const rho_measure = "voltage_clamp_measure_rho";
    // Union of the fixed nodes of all conductors
    char const* const fixed_nodes = "voltage_clamp_fixed";
    // Nodes joined to a PEC wall by frozen edges (the wall-connected ground)
    char const* const wall_reference = "voltage_clamp_wall_reference";

    amrex::BoxArray NodalBoxArray (WarpX const& warpx)
    {
        return amrex::convert(warpx.boxArray(lev), amrex::IntVect::TheNodeVector());
    }

    /* Abort outside the supported envelope. The observer is exact when rho and J
     * satisfy discrete continuity on the staircase: one level, explicit staggered
     * Yee, charge-conserving deposition, no filter. Particle shapes above 1 need rho
     * deposited with the EB reduced shape that Esirkepov J uses. Shapes 2 and 3 are
     * verified with periodic z boundaries only: with z faces, and for shape 4, the
     * reading drifts from the line integral of E_r and B grows. */
    void CheckSupported (WarpX& warpx)
    {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(EB::enabled(),
            "The voltage clamp requires an embedded boundary");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(warpx.maxLevel() == 0,
            "The voltage clamp supports one AMR level");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(WarpX::n_rz_azimuthal_modes == 1,
            "The voltage clamp supports RZ mode m=0 only");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(warpx.Geom(lev).ProbLo(0) == 0._rt,
            "The voltage clamp requires an RZ domain that includes the axis");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::Yee &&
            WarpX::grid_type == GridType::Staggered &&
            warpx.evolve_scheme == EvolveScheme::Explicit &&
            WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::None,
            "The voltage clamp requires the explicit staggered Yee solver");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            warpx.GetEMSolverMedium() == MediumForEM::Vacuum && !warpx.HasMirrors() &&
            !warpx.DoFluidSpecies() && WarpX::do_moving_window == 0 &&
            WarpX::gamma_boost == 1._rt,
            "The voltage clamp requires a vacuum medium, no mirrors, no fluids, a fixed "
            "window and the laboratory frame");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            !WarpX::use_filter &&
            WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov,
            "The voltage clamp requires Esirkepov deposition and no current/charge filter");
        // Particles must gather from Efield_fp itself: with energy-conserving gathering
        // and no external E read from file, Efield_aux is an alias of Efield_fp on
        // level 0, so a correction made after a step is seen by the next push.
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            WarpX::field_gathering_algo == GatheringAlgo::EnergyConserving &&
            warpx.GetPartContainer().m_E_ext_particle_s != "read_from_file",
            "The voltage clamp requires energy-conserving field gathering and no "
            "particle E field read from file");
        auto const z_face = [] (FieldBoundaryType b) {
            return b == FieldBoundaryType::PEC || b == FieldBoundaryType::PEC_Insulator ||
                   b == FieldBoundaryType::PMC;
        };
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            WarpX::field_boundary_lo[0] == FieldBoundaryType::None &&
            WarpX::field_boundary_hi[0] == FieldBoundaryType::PEC &&
            (warpx.Geom(lev).isPeriodic(1) ||
             (z_face(WarpX::field_boundary_lo[1]) && z_face(WarpX::field_boundary_hi[1]))),
            "The voltage clamp supports a PEC outer radius and two periodic z boundaries, "
            "or PEC, pec_insulator or PMC z boundaries");
        // A PMC face is a symmetry plane: particles reflect there, so no charge is left on it
        auto const symmetric = [] (FieldBoundaryType f, ParticleBoundaryType p) {
            return f != FieldBoundaryType::PMC || p == ParticleBoundaryType::Reflecting;
        };
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            symmetric(WarpX::field_boundary_lo[1], WarpX::particle_boundary_lo[1]) &&
            symmetric(WarpX::field_boundary_hi[1], WarpX::particle_boundary_hi[1]),
            "The voltage clamp supports a PMC z face only as a symmetry plane, with "
            "reflecting particles");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            WarpX::nox == 1 || (WarpX::nox <= 3 && warpx.Geom(lev).isPeriodic(1)),
            "The voltage clamp supports particle_shape = 2 or 3 only with periodic z "
            "boundaries, and not particle_shape = 4");
    }

    // --- z faces ---------------------------------------------------------------

    /* What a z face fixes for the clamp. A pec_insulator face prescribes, on its
     * insulator area, either the tangential E (voltage mode) or the tangential B
     * (current mode); see PEC_Insulator.cpp.
     *   PEC: E_r = 0 on the face, so psi = 0 there (grounded).
     *   Voltage: E_r on the whole face is prescribed (0 on its PEC part), so a correction
     *     must not change it: psi = 0 on the face, as for PEC. The prescribed E_r gives
     *     the face a potential, which induces charge on the conductors (DriveCharge).
     *   Current: E_r on the insulator part evolves, so psi is free there. The field update
     *     then conserves the face-node charge eps0 [V D_r(E_r) + A E_z(dz/2)], with the full
     *     node volume V and face area A, and no flux through z = -dz/2 (B_theta is
     *     prescribed in the guard cell): the unit potentials satisfy this face equation, so
     *     a correction adds no charge to the insulator.
     *   PMC: a symmetry plane (reflecting particles). E_z is odd and E_r even about the face,
     *     so psi is free there with the mirror (Neumann) face equation, and a face node holds
     *     half its node volume (the mirror image holds the other half; WarpX folds rho there,
     *     doubling it). A conductor may end on the face. */
    enum class ZFace { Periodic, PEC, Voltage, Current, PMC };

    struct FaceInfo
    {
        ZFace type;
        // E_r edges i >= junction (radial cell index) are PEC: the face nodes i >= junction
        // are joined to the grounded outer wall along the face
        int junction;
    };

    FaceInfo GetFaceInfo (WarpX& warpx, int side)
    {
        auto const boundary = (side == 0) ? WarpX::field_boundary_lo[1]
                                          : WarpX::field_boundary_hi[1];
        int const nr = warpx.Geom(lev).Domain().length(0);
        if (boundary == FieldBoundaryType::Periodic) { return {ZFace::Periodic, nr}; }
        if (boundary == FieldBoundaryType::PEC) { return {ZFace::PEC, 0}; }
        if (boundary == FieldBoundaryType::PMC) { return {ZFace::PMC, nr}; }
        // pec_insulator: insulator where the area expression in (r, 0) is > 0, evaluated at
        // the E_r edge centres as in PEC_Insulator.cpp
        auto const& insulator = warpx.GetPECInsulatorBoundary();
        auto const area = insulator.GetAreaParser(1, side);
        amrex::Real const dr = warpx.Geom(lev).CellSize(0);
        auto const is_insulator = [&] (int i) { return area((i + 0.5_rt) * dr, 0._rt) > 0._rt; };
        int junction = nr;
        while (junction > 0 && !is_insulator(junction - 1)) { --junction; }
        if (junction == 0) { return {ZFace::PEC, 0}; } // no insulator area
        bool const e_set = insulator.IsESet(1, side) != 0;
        bool const b_set = insulator.IsBSet(1, side) != 0;
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(e_set != b_set,
            "The voltage clamp supports pec_insulator z faces that prescribe either the "
            "tangential E (voltage mode) or the tangential B (current mode), not both or "
            "neither");
        if (e_set) { return {ZFace::Voltage, junction}; }
        // A PEC plate inside the insulator area of a current-mode face is not joined to
        // the ground: it floats, and the clamp has no conductor for it
        bool inner_plate = false;
        for (int i = 0; i < junction; ++i) { inner_plate = inner_plate || !is_insulator(i); }
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(!inner_plate,
            "On a current-mode pec_insulator z face, the voltage clamp requires the PEC part "
            "to be joined to the outer wall (a PEC plate inside the insulator area floats)");
        return {ZFace::Current, junction};
    }

    // Both z faces, {lower, upper}. Evaluated once per call of the functions below.
    using Faces = std::array<FaceInfo, 2>;
    Faces GetFaces (WarpX& warpx) { return {GetFaceInfo(warpx, 0), GetFaceInfo(warpx, 1)}; }

    bool AnyCurrentFace (Faces const& faces)
    {
        return faces[0].type == ZFace::Current || faces[1].type == ZFace::Current;
    }

    /* Whether free face nodes can hold charge that no particle carries (charge that
     * particles left there). The observer then pairs psi with the field charge on free
     * nodes instead of the deposited rho (see ChargeState). */
    bool FieldPairing (Faces const& faces) { return AnyCurrentFace(faces); }

    bool AnyPMCFace (Faces const& faces)
    {
        return faces[0].type == ZFace::PMC || faces[1].type == ZFace::PMC;
    }

    // --- Geometry: everything specific to RZ is in the helpers below ---------

    /* Node classes on the staircase. A node is fixed if it ends a frozen E edge (an
     * Er or Ez edge that the EB update mask excludes from the FDTD update). Wall
     * nodes lie on a grounded PEC domain boundary. E_theta is not used: in RZ m=0 it
     * belongs to the decoupled TE fields and does not enter div E. */
    struct Staircase
    {
        amrex::Array4<int const> ur, uz;
        amrex::IntVect dlo, dhi;
        bool z_periodic;
        ZFace face_lo, face_hi;
        int junction_lo, junction_hi;

        // Node (i,j) is fixed if any of its four edges is frozen: the Er edges to its
        // left (i-1) and right (i), and the Ez edges below (j-1) and above (j).
        // Edges outside a non-periodic domain do not exist and are skipped.
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool fixed (int i, int j, int k) const noexcept
        {
            return (i > dlo[0] && ur(i-1,j,k) == 0) || (i < dhi[0] && ur(i,j,k) == 0) ||
                ((z_periodic || j > dlo[1]) && uz(i,j-1,k) == 0) ||
                ((z_periodic || j < dhi[1]) && uz(i,j,k) == 0);
        }

        // Face node of a current-mode z face inside its insulator area (E_r free on both
        // sides): psi is solved for there
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool current_face (int i, int j) const noexcept
        {
            return (face_lo == ZFace::Current && j == dlo[1] && i < junction_lo) ||
                   (face_hi == ZFace::Current && j == dhi[1] && i < junction_hi);
        }

        // Face node of a voltage-mode z face inward of its outermost gap: its potential is
        // set by the prescribed E_r, so it is neither free nor grounded
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool driven (int i, int j) const noexcept
        {
            return (face_lo == ZFace::Voltage && j == dlo[1] && i < junction_lo) ||
                   (face_hi == ZFace::Voltage && j == dhi[1] && i < junction_hi);
        }

        // Face node of a PMC z face (a symmetry plane)
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool pmc_face (int j) const noexcept
        {
            return (face_lo == ZFace::PMC && j == dlo[1]) ||
                   (face_hi == ZFace::PMC && j == dhi[1]);
        }

        // psi = 0: the outer radius, and the z faces (unless periodic or PMC) except the
        // insulator area of current-mode faces. The axis is not a wall.
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool wall (int i, int j) const noexcept
        {
            bool const face = (face_lo != ZFace::Periodic && face_lo != ZFace::PMC &&
                               j == dlo[1]) ||
                              (face_hi != ZFace::Periodic && face_hi != ZFace::PMC &&
                               j == dhi[1]);
            return i == dhi[0] || (face && !current_face(i, j));
        }
    };

    Staircase MakeStaircase (WarpX& warpx, amrex::MFIter const& mfi, Faces const& faces)
    {
        auto& update = warpx.GetEBUpdateEFlag_fp()[lev];
        amrex::Box const domain = amrex::surroundingNodes(warpx.Geom(lev).Domain());
        return {update[0]->const_array(mfi), update[2]->const_array(mfi),
                domain.smallEnd(), domain.bigEnd(), warpx.Geom(lev).isPeriodic(1),
                faces[0].type, faces[1].type, faces[0].junction, faces[1].junction};
    }

    /* Node volumes: 2 pi r dr dz off axis. On the axis, pi dr^2 dz times an axis
     * factor: RZAxisVolumeFactor() for the deposited rho (as in
     * ApplyInverseVolumeScalingToChargeDensity; 1/3 with the Verboncoeur correction)
     * and 1/4 for the divergence control volume r <= dr/2. PMC face nodes hold half a
     * node volume; WarpX folds (doubles) rho there, so V rho is the node's charge. */
    void FillMeasure (WarpX& warpx, amrex::MultiFab& measure, amrex::Real axis_factor)
    {
        auto const dx = warpx.Geom(lev).CellSizeArray();
        auto const owner = measure.OwnerMask(warpx.Geom(lev).periodicity());
        auto const faces = GetFaces(warpx);
        for (amrex::MFIter mfi(measure); mfi.isValid(); ++mfi) {
            auto const sc = MakeStaircase(warpx, mfi, faces);
            auto const m = measure.array(mfi);
            auto const own = owner->const_array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                amrex::Real const r = i * dx[0];
                amrex::Real const radial = (i == 0) ? MathConst::pi * dx[0] * axis_factor
                                                    : 2._rt * MathConst::pi * r;
                amrex::Real const half = sc.pmc_face(j) ? 0.5_rt : 1._rt;
                m(i,j,k) = own(i,j,k) ? half * radial * dx[0] * dx[1] : 0._rt;
            });
        }
    }

    /* sum_nodes a b measure (each node once). With a mask, only nodes where
     * (mask != 0) == on_mask contribute. */
    amrex::Real Integrate (amrex::MultiFab const& a, amrex::MultiFab const& b,
                           amrex::MultiFab const& measure,
                           amrex::MultiFab const* mask = nullptr, bool on_mask = true)
    {
        amrex::ReduceOps<amrex::ReduceOpSum> op;
        amrex::ReduceData<amrex::Real> data(op);
        for (amrex::MFIter mfi(measure); mfi.isValid(); ++mfi) {
            auto const aa = a.const_array(mfi);
            auto const ba = b.const_array(mfi);
            auto const ma = measure.const_array(mfi);
            auto const sel = mask ? mask->const_array(mfi) : amrex::Array4<amrex::Real const>{};
            bool const masked = mask != nullptr;
            op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                -> amrex::GpuTuple<amrex::Real>
            {
                bool const use = !masked || ((sel(i,j,k) != 0._rt) == on_mask);
                return {use ? aa(i,j,k) * ba(i,j,k) * ma(i,j,k) : 0._rt};
            });
        }
        amrex::Real sum = amrex::get<0>(data.value());
        amrex::ParallelDescriptor::ReduceRealSum(sum);
        return sum;
    }

    // Register a nodal field once; later calls (e.g. a second solve) reuse it
    void AllocNodal (WarpX& warpx, std::string const& name)
    {
        if (!warpx.m_fields.has(name, lev)) {
            warpx.m_fields.alloc_init(name, lev, NodalBoxArray(warpx),
                warpx.DistributionMap(lev), 1, amrex::IntVect(1), 0._rt);
        }
    }

    // Register a vector field with the layout of Efield_fp (staggering, guard cells),
    // so that it can be added to Efield_fp and read by the FDTD divergence
    void AllocLikeE (WarpX& warpx, std::string const& name)
    {
        using ablastr::fields::Direction;
        for (int d = 0; d < 3; ++d) {
            if (warpx.m_fields.has(name, Direction{d}, lev)) { continue; }
            auto const* e = warpx.m_fields.get(warpx::fields::FieldType::Efield_fp,
                                               Direction{d}, lev);
            warpx.m_fields.alloc_init(name, Direction{d}, lev, e->boxArray(),
                e->DistributionMap(), 1, e->nGrowVect(), 0._rt);
        }
    }

    /* Potential on the frozen-edge staircase:
     *   phi = selector (0 or 1) on the fixed nodes, 0 on the PEC walls,
     *   div grad phi = -source/eps0 elsewhere (MLEBNodeFDLaplacian on an all-regular
     *   geometry, fixed nodes as overset mask), then E = -grad phi with the Yee
     *   gradient, so curl E = 0 and the frozen edges stay zero. */
    amrex::Real SolveStaircase (int k, std::string const& selector,
                                amrex::MultiFab const* source,
                                amrex::Real rtol, int max_iter)
    {
        auto& warpx = WarpX::GetInstance();
        CheckSupported(warpx);
        auto const faces = GetFaces(warpx);
        auto const& geom = warpx.Geom(lev);
        auto const period = geom.periodicity();
        // The fixed-node test reads the Er and Ez update flags of neighbouring edges,
        // which for nodes on a box edge lie in the guard cells: refresh them from the
        // valid data of the neighbouring boxes (the flags themselves do not change).
        auto& update = warpx.GetEBUpdateEFlag_fp()[lev];
        update[0]->FillBoundary(period);
        update[2]->FillBoundary(period);

        AllocNodal(warpx, PhiName(k));
        AllocLikeE(warpx, EFieldName(k));
        // phi: potential (initial guess and Dirichlet values); weight: indicator s_k of
        // the conductor's fixed nodes; overset: 1 where phi is solved for, 0 where it is
        // imposed; invalid: per-node result of the selector checks below.
        amrex::MultiFab& phi = *warpx.m_fields.get(PhiName(k), lev);
        amrex::MultiFab weight(phi.boxArray(), phi.DistributionMap(), 1, 0);
        amrex::iMultiFab overset(phi.boxArray(), phi.DistributionMap(), 1, 0);
        amrex::iMultiFab invalid(phi.boxArray(), phi.DistributionMap(), 1, 0);

        amrex::Parser const parser = utils::parser::makeParser(selector, {"x", "y", "z"});
        auto const select = parser.compile<3>();
        auto const dx = geom.CellSizeArray();
        amrex::Real const zlo = geom.ProbLo(1);
        amrex::Box const domain = amrex::surroundingNodes(geom.Domain());
        auto const dlo = domain.smallEnd();
        auto const dhi = domain.bigEnd();
        for (amrex::MFIter mfi(phi); mfi.isValid(); ++mfi) {
            auto const sc = MakeStaircase(warpx, mfi, faces);
            auto const p = phi.array(mfi);
            auto const w = weight.array(mfi);
            auto const m = overset.array(mfi);
            auto const bad = invalid.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int kk)
            {
                // node (r, z) -> parser (x, y, z) = (r, 0, z)
                auto const s_at = [=] (int ii, int jj) {
                    return select(ii*dx[0], 0._rt, zlo + jj*dx[1]);
                };
                amrex::Real const s = s_at(i, j);
                bool const fixed = sc.fixed(i,j,kk);
                bool const wall = sc.wall(i,j);
                p(i,j,kk) = (fixed && s == 1._rt) ? 1._rt : 0._rt;
                w(i,j,kk) = p(i,j,kk);
                m(i,j,kk) = (fixed || wall) ? 0 : 1; // overset: 1 = unknown
                // The selector must be 0 or 1 on fixed nodes, constant across frozen
                // edges (one value per conductor) and equal on periodic copies.
                // Wall nodes are the grounded reference (phi = 0 in every solve), so a
                // selected conductor must not touch a wall: it would need phi = 1 and
                // phi = 0 at once (physically, it is shorted to ground). A conductor
                // joined to a wall is part of the ground and gets no unit solve (the
                // Python driver skips it, see GroundOverlap and CheckSelection).
                bad(i,j,kk) = fixed && (
                    (s != 0._rt && s != 1._rt) || (wall && s != 0._rt) ||
                    (i < dhi[0] && sc.ur(i,j,kk) == 0 && s != s_at(i+1, j)) ||
                    (j < dhi[1] && sc.uz(i,j,kk) == 0 && s != s_at(i, j+1)) ||
                    (sc.z_periodic && j == dlo[1] && s != s_at(i, dhi[1])));
                // A conductor touching a driven face section is at the potential the
                // prescribed E_r gives it (the gap acts as an ideal voltage source)
                if (fixed && sc.driven(i,j)) { bad(i,j,kk) = 2; }
            });
        }
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(invalid.max(0) < 2,
            "A conductor touches a voltage-mode pec_insulator z face inward of its outermost "
            "gap: its potential is set by the prescribed field, so the clamp cannot hold it");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(invalid.max(0) == 0,
            "The voltage-clamp selector must be 0 or 1 on every fixed node and constant "
            "on each conductor; a conductor joined to a PEC domain wall is part of the "
            "ground and has no unit solve");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(source != nullptr ||
            weight.sum_unique(0, false, period) > 0._rt,
            "The voltage-clamp selector does not select any fixed node");
        // Nodes shared by two boxes, or periodic copies, must hold the same value
        phi.OverrideSync(period);
        weight.OverrideSync(period);
        overset.OverrideSync(period);

        // Keep s_k for the observer (the grounded solve, k < 0, has no conductor)
        if (k >= 0) {
            AllocNodal(warpx, WeightName(k));
            amrex::MultiFab::Copy(*warpx.m_fields.get(WeightName(k), lev), weight,
                                  0, 0, 1, 0);
        }

        // Right-hand side: zero for the unit solves; -rho/eps0 on the unknown nodes for
        // the grounded solve (on imposed nodes the right-hand side is not used).
        amrex::MultiFab rhs(phi.boxArray(), phi.DistributionMap(), 1, 0);
        rhs.setVal(0._rt);
        if (source != nullptr) {
            for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi) {
                auto const r = rhs.array(mfi);
                auto const q = source->const_array(mfi);
                auto const m = overset.const_array(mfi);
                amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int kk)
                {
                    r(i,j,kk) = m(i,j,kk) ? -q(i,j,kk) / PhysConst::epsilon_0 : 0._rt;
                });
            }
        }

        // The potential must be imposed on the staircase nodes, which are WarpX's
        // electromagnetic representation of the conductors. ablastr's computePhi (the
        // electrostatic solver) imposes it on the EB surface instead, so it cannot be
        // reused here. The conductors enter only through the overset mask; the operator
        // is built on a local all-regular EB index space, leaving WarpX's EB untouched.
        amrex::EB2::AllRegularIF const all_regular;
        amrex::EB2::GeometryShop<amrex::EB2::AllRegularIF> const shop(all_regular);
        // IndexSpaceImp arguments: no required coarsening, coarsen as far as possible
        // for MLMG (same limit as in WarpXInitEB.cpp), one EB ghost cell, build coarse
        // levels by coarsening, no domain-face extension, default coarsening option.
        constexpr int required_coarsening_level = 0;
        constexpr int max_coarsening_level = 20;
        constexpr int eb_ngrow = 1;
        constexpr bool build_coarse_level_by_coarsening = true;
        constexpr bool extend_domain_face = false;
        constexpr int num_coarsen_opt = 0;
        amrex::EB2::IndexSpaceImp<decltype(shop)> index(shop, geom,
            required_coarsening_level, max_coarsening_level, eb_ngrow,
            build_coarse_level_by_coarsening, extend_domain_face, num_coarsen_opt);
        // One ghost cell each for the EB cell flags, the volume fractions and centroids,
        // and the face and boundary data
        auto const factory = amrex::makeEBFabFactory(&index, geom, warpx.boxArray(lev),
            warpx.DistributionMap(lev), {1, 1, 1}, amrex::EBSupport::full);
        // Multigrid hierarchy and bottom solve from the warpx.self_fields_* options, which
        // are shared with the electrostatic solver; the tolerance and iteration cap come
        // from the caller, and the verbosity stays at the MLMG default. Unless the user sets
        // warpx.self_fields_max_coarsening_level, coarsen only once: the conductors enter
        // only through the overset mask, and the solve fails to converge once coarse cells
        // are wider than a conductor (seen with 3 or more coarsenings of a rod 6.6 cells
        // in radius). This solve runs once per conductor, so robustness is preferred over speed;
        // a cap derived from the conductor size, or another bottom solver, may be faster.
        constexpr int default_max_coarsening_level = 1;
        auto mlmg_options = warpx.GetElectrostaticSolver().m_mlmg_options;
        mlmg_options.max_iters = max_iter;
        mlmg_options.verbosity = 1;
        if (mlmg_options.max_coarsening_level < 0) {
            mlmg_options.max_coarsening_level = default_max_coarsening_level;
        }
        amrex::LPInfo info;
        ablastr::fields::applyMLMGOptions(info, mlmg_options);
        amrex::MLEBNodeFDLaplacian linop({geom}, {warpx.boxArray(lev)},
            {warpx.DistributionMap(lev)}, info, {factory.get()});
        // Vacuum Laplacian in cylindrical coordinates: div(sigma grad phi) with sigma = 1
        linop.setRZ(true);
        linop.setSigma({1._rt, 1._rt});
        linop.setAlpha(0._rt);
        // Domain boundary conditions: the axis, the PEC outer wall, and per z face periodic,
        // Dirichlet (PEC and voltage mode) or Neumann (PMC, and current mode, whose PEC part
        // is imposed through the overset mask). The Poisson boundary handler does not accept
        // pec_insulator faces.
        auto const face_bc = [] (FieldBoundaryType b, ZFace f) {
            if (b == FieldBoundaryType::Periodic) { return amrex::LinOpBCType::Periodic; }
            return (f == ZFace::Current || f == ZFace::PMC) ? amrex::LinOpBCType::Neumann
                                                            : amrex::LinOpBCType::Dirichlet;
        };
        ZFace const face_lo = faces[0].type;
        ZFace const face_hi = faces[1].type;
        linop.setDomainBC(
            {amrex::LinOpBCType::Neumann, face_bc(WarpX::field_boundary_lo[1], face_lo)},
            {amrex::LinOpBCType::Dirichlet, face_bc(WarpX::field_boundary_hi[1], face_hi)});
        linop.setOversetMask(lev, overset);
        amrex::MLMG mlmg(linop);
        ablastr::fields::applyMLMGOptions(mlmg, mlmg_options);
        amrex::Real residual = mlmg.solve({&phi}, {&rhs}, rtol, 0._rt);
        phi.FillBoundary(period);

        // Current-mode faces: the multigrid Neumann condition mirrors phi about the face
        // node (face equation D_r grad phi + 2 (phi_in - phi)/dz^2 = s), while the field
        // update conserves the face charge with D_r grad phi + (phi_in - phi)/dz^2 = s (see
        // ZFace). Iterate with the difference (phi_in - phi)/dz^2 moved to the right-hand
        // side until the field update's face equation holds; this contracts by about 1/2
        // per iteration. Each solve starts from the last phi.
        if (face_lo == ZFace::Current || face_hi == ZFace::Current) {
            amrex::MultiFab base(rhs.boxArray(), rhs.DistributionMap(), 1, 0);
            amrex::MultiFab::Copy(base, rhs, 0, 0, 1, 0);
            amrex::MultiFab lphi(rhs.boxArray(), rhs.DistributionMap(), 1, 0);
            amrex::Real const dz2 = dx[1] * dx[1];
            // phi is of order 1 in the unit solves; the grounded solve scales with its source.
            // The tolerance stays above round-off, so a tiny rtol cannot stall the iteration.
            amrex::Real const scale = std::max(phi.norm0(), dz2 * base.norm0());
            amrex::Real const eps = std::numeric_limits<amrex::Real>::epsilon();
            amrex::Real const tol = std::max(rtol, 100._rt * eps) * scale;
            constexpr int max_face_iterations = 200;
            bool converged = false;
            for (int iter = 0; iter < max_face_iterations && !converged; ++iter) {
                // L_N phi: the multigrid operator with its Neumann face equation
                mlmg.apply({&lphi}, {&phi});
                amrex::ReduceOps<amrex::ReduceOpMax> op;
                amrex::ReduceData<amrex::Real> data(op);
                for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi) {
                    auto const sc = MakeStaircase(warpx, mfi, faces);
                    auto const p = phi.const_array(mfi);
                    auto const lp = lphi.const_array(mfi);
                    auto const m = overset.const_array(mfi);
                    auto const s = base.const_array(mfi);
                    auto const r = rhs.array(mfi);
                    op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int kk)
                        -> amrex::GpuTuple<amrex::Real>
                    {
                        if (!m(i,j,kk) || !sc.current_face(i,j)) { return {0._rt}; }
                        int const jin = (j == dlo[1]) ? j + 1 : j - 1;
                        amrex::Real const half_axial = (p(i,jin,kk) - p(i,j,kk)) / dz2;
                        r(i,j,kk) = s(i,j,kk) + half_axial;
                        // Field update's face equation: L_N phi less half its axial term
                        return {amrex::Math::abs(lp(i,j,kk) - half_axial - s(i,j,kk))};
                    });
                }
                amrex::Real face_residual = amrex::get<0>(data.value());
                amrex::ParallelDescriptor::ReduceRealMax(face_residual);
                converged = face_residual * dz2 <= tol;
                if (!converged) {
                    // Absolute target: a tenth of the face tolerance, in units of the operator
                    residual = mlmg.solve({&phi}, {&rhs}, rtol, 0.1_rt * tol / dz2);
                    phi.FillBoundary(period);
                }
            }
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(converged,
                "The voltage-clamp unit solve did not converge on a current-mode "
                "pec_insulator face");
        }

        // E_k = -grad phi with the electrostatic solver's Yee gradient (beta = 0): curl-free,
        // and zero on frozen edges because both nodes of such an edge have equal phi.
        ablastr::fields::VectorField const efield = warpx.m_fields.get_alldirs(EFieldName(k), lev);
        for (auto* e : efield) { e->setVal(0._rt); }
        ablastr::fields::MultiLevelVectorField const e_levels{efield};
        ablastr::fields::MultiLevelScalarField const phi_levels{&phi};
        warpx.GetElectrostaticSolver().computeE(e_levels, phi_levels, {0._rt, 0._rt, 0._rt});
        for (auto* e : efield) { e->FillBoundary(period); }
        return residual;
    }

    /* Wall-connected ground: reference = 1 on the nodes that frozen edges join to a PEC
     * wall. The frozen edges carry no field, so such a conductor is at the wall
     * potential: it is part of the grounded reference and has no unit solve. The search
     * runs once at setup, on a copy of the frozen-edge graph on every rank (two
     * integers per node). */
    void MarkWallReference (WarpX& warpx, amrex::MultiFab& reference)
    {
        auto const& geom = warpx.Geom(lev);
        amrex::Box const domain = amrex::surroundingNodes(geom.Domain());
        auto const lo = domain.smallEnd();
        auto const hi = domain.bigEnd();
        bool const z_periodic = geom.isPeriodic(1);
        // Graph nodes (i, row); with periodic z the first and last node rows are the
        // same nodes, so the rows wrap around
        int const nr = domain.length(0);
        int const nrow = z_periodic ? domain.length(1) - 1 : domain.length(1);
        int const count = nr * nrow;
        auto const node = [=] AMREX_GPU_HOST_DEVICE (int i, int j) {
            return i - lo[0] + nr * ((j - lo[1]) % nrow);
        };

        // Frozen edges: [node] radial edge to (i+1, j), [count + node] axial edge to
        // (i, j+1). Shared box faces and the wrapped periodic row write the same edge
        // more than once (always the value 1), so the loop is amrex::For with atomics.
        auto& update = warpx.GetEBUpdateEFlag_fp()[lev];
        amrex::Gpu::DeviceVector<int> device_edges(2*count, 0);
        int* const edges = device_edges.data();
        for (amrex::MFIter mfi(*update[0]); mfi.isValid(); ++mfi) {
            auto const ur = update[0]->const_array(mfi);
            auto const uz = update[2]->const_array(mfi);
            amrex::For(amrex::surroundingNodes(amrex::enclosedCells(mfi.validbox())),
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int const n = node(i,j);
                if (i < hi[0] && ur(i,j,k) == 0) { amrex::Gpu::Atomic::Max(edges + n, 1); }
                if (j < hi[1] && uz(i,j,k) == 0) { amrex::Gpu::Atomic::Max(edges + count + n, 1); }
            });
        }
        std::vector<int> host_edges(2*count);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_edges.begin(), device_edges.end(),
                         host_edges.begin());
        amrex::ParallelDescriptor::ReduceIntMax(host_edges.data(), 2*count);

        // Breadth-first search along frozen edges, starting from all grounded wall nodes:
        // the outer radius, and the z face nodes joined to it along the face (all of a PEC
        // face; the PEC part outside the outermost insulator of a pec_insulator face)
        std::vector<int> grounded(count, 0);
        std::queue<int> queue;
        auto const visit = [&] (int i, int row) {
            int const n = i + nr*row;
            if (grounded[n] == 0) { grounded[n] = 1; queue.push(n); }
        };
        for (int row = 0; row < nrow; ++row) { visit(nr-1, row); }
        if (!z_periodic) {
            auto const faces = GetFaces(warpx);
            int const junction_lo = faces[0].junction;
            int const junction_hi = faces[1].junction;
            for (int i = 0; i < nr; ++i) {
                if (i >= junction_lo) { visit(i, 0); }
                if (i >= junction_hi) { visit(i, nrow-1); }
            }
        }
        while (!queue.empty()) {
            int const n = queue.front();
            queue.pop();
            int const i = n % nr;
            int const row = n / nr;
            int const up = z_periodic ? (row + 1) % nrow : row + 1;
            int const down = z_periodic ? (row - 1 + nrow) % nrow : row - 1;
            if (i < nr-1 && host_edges[n]) { visit(i+1, row); }
            if (i > 0 && host_edges[n-1]) { visit(i-1, row); }
            if (up < nrow && host_edges[count + n]) { visit(i, up); }
            if (down >= 0 && host_edges[count + i + nr*down]) { visit(i, down); }
        }

        amrex::Gpu::DeviceVector<int> device_grounded(count);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, grounded.begin(), grounded.end(),
                         device_grounded.begin());
        int const* const g = device_grounded.data();
        for (amrex::MFIter mfi(reference); mfi.isValid(); ++mfi) {
            auto const r = reference.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                r(i,j,k) = g[node(i,j)] ? 1._rt : 0._rt;
            });
        }
        amrex::Gpu::streamSynchronize();
    }

    // Indicator of the fixed and wall nodes (psi imposed), for the observer; filled once
    amrex::MultiFab const& FixedNodes (WarpX& warpx)
    {
        if (!warpx.m_fields.has(fixed_nodes, lev)) {
            AllocNodal(warpx, fixed_nodes);
            amrex::MultiFab& mask = *warpx.m_fields.get(fixed_nodes, lev);
            auto const faces = GetFaces(warpx);
            warpx.GetEBUpdateEFlag_fp()[lev][0]->FillBoundary(warpx.Geom(lev).periodicity());
            warpx.GetEBUpdateEFlag_fp()[lev][2]->FillBoundary(warpx.Geom(lev).periodicity());
            for (amrex::MFIter mfi(mask); mfi.isValid(); ++mfi) {
                auto const sc = MakeStaircase(warpx, mfi, faces);
                auto const f = mask.array(mfi);
                amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    f(i,j,k) = (sc.fixed(i,j,k) || sc.wall(i,j)) ? 1._rt : 0._rt;
                });
            }
        }
        return *warpx.m_fields.get(fixed_nodes, lev);
    }

    // The wall-connected ground, searched once and kept
    amrex::MultiFab const& WallReference (WarpX& warpx)
    {
        if (!warpx.m_fields.has(wall_reference, lev)) {
            AllocNodal(warpx, wall_reference);
            MarkWallReference(warpx, *warpx.m_fields.get(wall_reference, lev));
        }
        return *warpx.m_fields.get(wall_reference, lev);
    }

    std::unique_ptr<amrex::MultiFab> NodalDivE (WarpX& warpx, std::string const& name)
    {
        // The divergence stencil reads guard cells; syncing them from valid data
        // keeps the result independent of the domain decomposition.
        ablastr::fields::VectorField const efield = warpx.m_fields.get_alldirs(name, lev);
        auto const faces = GetFaces(warpx);
        if (AnyPMCFace(faces)) {
            // Mirror images of E in the guard cells of PMC faces (the unit fields never pass
            // through WarpX's boundary routine). At a PMC face E has the symmetry that B has
            // at a PEC wall, so WarpX fills them with its PEC routine for B, as
            // WarpX::ApplyEfieldBoundary does.
            PEC::ApplyPECtoBfield(efield, WarpX::field_boundary_lo, WarpX::field_boundary_hi,
                FieldBoundaryType::PMC, warpx.get_ng_fieldgather(), warpx.Geom(lev), lev,
                PatchType::fine, warpx.refRatio());
        }
        for (auto* e : efield) { e->FillBoundary(warpx.Geom(lev).periodicity()); }
        // The FDTD solver's own nodal divergence, so the observer sees exactly the
        // discrete Gauss law of the field update
        auto div_e = std::make_unique<amrex::MultiFab>(
            NodalBoxArray(warpx), warpx.DistributionMap(lev), 1, 0);
        warpx.get_pointer_fdtd_solver_fp(lev)->ComputeDivE(efield, *div_e);
        // Current-mode faces: the guard E_z holds the even mirror (PEC_Insulator.cpp), but
        // the field update has no flux through z = -dz/2 there (see ZFace). Remove the
        // guard term from the face divergence, so that eps0 V div E is the charge the field
        // update conserves on the face.
        if (AnyCurrentFace(faces)) {
            amrex::Real const inv_dz = 1._rt / warpx.Geom(lev).CellSize(1);
            for (amrex::MFIter mfi(*div_e); mfi.isValid(); ++mfi) {
                auto const sc = MakeStaircase(warpx, mfi, faces);
                auto const d = div_e->array(mfi);
                auto const ez = efield[2]->const_array(mfi);
                amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    if (!sc.current_face(i,j)) { return; }
                    // The divergence uses (E_z(j) - E_z(j-1)) / dz; the guard cell is j-1 at
                    // the lower face and j at the upper face
                    d(i,j,k) += (j == sc.dlo[1]) ? ez(i,j-1,k) * inv_dz : -ez(i,j,k) * inv_dz;
                });
            }
        }
        return div_e;
    }

    // Fresh nodal physical charge density of all species (deposit, guard sum, boundary
    // folding and RZ volume scaling, i.e. finalized), without touching rho_fp. Within
    // the supported envelope (one level, no filter, no fluids, m=0) this equals the rho
    // the electrostatic solver would use.
    std::unique_ptr<amrex::MultiFab> DepositedRho (WarpX& warpx)
    {
        bool const local = false;
        bool const finalize = true;
        auto rho = warpx.GetPartContainer().GetChargeDensityOnLevel(lev, local, finalize);
        // The integrals below pair rho with fields on the field grids by MFIter
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            rho->boxArray() == NodalBoxArray(warpx) &&
            rho->DistributionMap() == warpx.DistributionMap(lev),
            "The voltage clamp requires particle and field grids to coincide");
        return rho;
    }
}

amrex::Real SolveUnitPotential (int k, std::string const& selector,
                                amrex::Real rtol, int max_iter)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(k >= 0, "Conductor indices start at 0");
    auto& warpx = WarpX::GetInstance();
    // The node measures are the same for every conductor: fill them on the first call
    if (!warpx.m_fields.has(gauss_measure, lev)) {
        AllocNodal(warpx, gauss_measure);
        AllocNodal(warpx, rho_measure);
        FillMeasure(warpx, *warpx.m_fields.get(gauss_measure, lev), 0.25_rt);
        FillMeasure(warpx, *warpx.m_fields.get(rho_measure, lev),
                    warpx.RZAxisVolumeFactor());
    }
    return SolveStaircase(k, selector, nullptr, rtol, max_iter);
}

amrex::Real SolveGrounded (amrex::Real rtol, int max_iter)
{
    // All conductors at 0 V (selector "0") and the live charge as source
    auto const rho = DepositedRho(WarpX::GetInstance());
    return SolveStaircase(-1, "0", rho.get(), rtol, max_iter);
}

std::vector<amrex::Real> GroundOverlap (std::string const& selector)
{
    auto& warpx = WarpX::GetInstance();
    CheckSupported(warpx);
    auto const faces = GetFaces(warpx);
    auto const& geom = warpx.Geom(lev);
    auto const period = geom.periodicity();
    // The fixed-node test reads update flags in the guard cells (see SolveStaircase)
    auto& update = warpx.GetEBUpdateEFlag_fp()[lev];
    update[0]->FillBoundary(period);
    update[2]->FillBoundary(period);
    auto const& reference = WallReference(warpx);
    amrex::Parser const parser = utils::parser::makeParser(selector, {"x", "y", "z"});
    auto const select = parser.compile<3>();
    auto const dx = geom.CellSizeArray();
    amrex::Real const zlo = geom.ProbLo(1);
    // Indicators of the selected fixed nodes and of those among them on the ground
    amrex::MultiFab count(reference.boxArray(), reference.DistributionMap(), 2, 0);
    for (amrex::MFIter mfi(count); mfi.isValid(); ++mfi) {
        auto const sc = MakeStaircase(warpx, mfi, faces);
        auto const ref = reference.const_array(mfi);
        auto const c = count.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            bool const selected = sc.fixed(i,j,k) &&
                select(i*dx[0], 0._rt, zlo + j*dx[1]) == 1._rt;
            c(i,j,k,0) = selected ? 1._rt : 0._rt;
            c(i,j,k,1) = selected ? ref(i,j,k) : 0._rt;
        });
    }
    return {count.sum_unique(0, false, period), count.sum_unique(1, false, period)};
}

void CheckSelection (int n)
{
    auto& warpx = WarpX::GetInstance();
    // sum_k s_k must be exactly 1 on every fixed node: each node belongs to one listed
    // conductor (an unlisted conductor would have no unit field and float unobserved) ...
    amrex::MultiFab sum(NodalBoxArray(warpx), warpx.DistributionMap(lev), 1, 0);
    sum.setVal(0._rt);
    for (int k = 0; k < n; ++k) {
        amrex::MultiFab::Add(sum, *warpx.m_fields.get(WeightName(k), lev), 0, 0, 1, 0);
    }
    // ... or to the wall-connected ground, which has no unit solve
    auto const& reference = WallReference(warpx);
    auto const faces = GetFaces(warpx);
    amrex::iMultiFab invalid(sum.boxArray(), sum.DistributionMap(), 1, 0);
    for (amrex::MFIter mfi(sum); mfi.isValid(); ++mfi) {
        auto const sc = MakeStaircase(warpx, mfi, faces);
        auto const s = sum.const_array(mfi);
        auto const ref = reference.const_array(mfi);
        auto const bad = invalid.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            bad(i,j,k) = sc.fixed(i,j,k) && s(i,j,k) != 1._rt - ref(i,j,k);
        });
    }
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(invalid.max(0) == 0,
        "Every fixed node must belong to exactly one conductor, or to a conductor joined "
        "to a PEC wall (the ground); list every conductor that does not touch a wall");
}

namespace
{
    std::vector<amrex::Real> GaussChargeOf (WarpX& warpx, amrex::MultiFab const& div_e, int n)
    {
        auto const& measure = *warpx.m_fields.get(gauss_measure, lev);
        std::vector<amrex::Real> charge(n);
        for (int k = 0; k < n; ++k) {
            charge[k] = PhysConst::epsilon_0 *
                Integrate(div_e, *warpx.m_fields.get(WeightName(k), lev), measure);
        }
        return charge;
    }

    std::string DriveWeightName (int k)
    {
        return "voltage_clamp_drive_weight_" + std::to_string(k);
    }

    // w_k(i) = dr sum_{b <= i} q_kb on the face rows of the voltage-mode faces (see DriveCharge)
    void FillDriveWeight (WarpX& warpx, Faces const& faces, int k, amrex::MultiFab& w)
    {
        using ablastr::fields::Direction;
        auto const& geom = warpx.Geom(lev);
        int const nr = geom.Domain().length(0);
        amrex::Real const dr = geom.CellSize(0);
        amrex::Real const dz = geom.CellSize(1);
        amrex::Box const domain = amrex::surroundingNodes(geom.Domain());
        auto const& measure = *warpx.m_fields.get(gauss_measure, lev);
        auto const& ez = *warpx.m_fields.get(EFieldName(k), Direction{2}, lev);
        // The valid region restricted to the node row jf, or an empty box
        auto const row_of = [] (amrex::Box b, int jf) {
            if (b.smallEnd(1) > jf || b.bigEnd(1) < jf) { return amrex::Box(); }
            b.setSmall(1, jf);
            b.setBig(1, jf);
            return b;
        };
        for (int side = 0; side < 2; ++side) {
            if (faces[side].type != ZFace::Voltage) { continue; }
            int const jf = (side == 0) ? domain.smallEnd(1) : domain.bigEnd(1);
            int const jc = (side == 0) ? jf : jf - 1; // first cell inside the domain
            amrex::Real const sign = (side == 0) ? 1._rt : -1._rt; // into the domain
            // q_kb on the face nodes (measure: A_b dz, each node once), gathered on every rank
            amrex::Gpu::DeviceVector<amrex::Real> device_q(nr + 1, 0._rt);
            amrex::Real* const q = device_q.data();
            for (amrex::MFIter mfi(measure); mfi.isValid(); ++mfi) {
                amrex::Box const b = row_of(mfi.validbox(), jf);
                if (!b.ok()) { continue; }
                auto const m = measure.const_array(mfi);
                auto const e = ez.const_array(mfi);
                amrex::ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int kk)
                {
                    // boxes sharing a face node may run concurrently on GPU streams
                    amrex::Gpu::Atomic::AddNoRet(&q[i],
                        sign * PhysConst::epsilon_0 * m(i,j,kk) / dz * e(i,jc,kk));
                });
            }
            std::vector<amrex::Real> host(nr + 1);
            amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_q.begin(), device_q.end(),
                             host.begin());
            amrex::ParallelDescriptor::ReduceRealSum(host.data(), nr + 1);
            // Prefix sum: host[i] = dr sum_{b <= i} q_kb on edge i
            amrex::Real sum = 0._rt;
            for (int i = 0; i < nr; ++i) { sum += host[i]; host[i] = dr * sum; }
            amrex::Gpu::DeviceVector<amrex::Real> device_w(nr);
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.begin() + nr,
                             device_w.begin());
            amrex::Real const* const wv = device_w.data();
            for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
                amrex::Box const b = row_of(mfi.validbox(), jf);
                if (!b.ok()) { continue; }
                auto const wa = w.array(mfi);
                amrex::ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int kk)
                {
                    wa(i,j,kk) = wv[i];
                });
            }
            amrex::Gpu::streamSynchronize();
        }
    }

    /* Charge that the potential of the voltage-mode z faces induces on the conductors at
     * 0 V. By reciprocity it is sum_b phi_b q_kb over the face nodes b: q_kb = +-eps0 A_b
     * E_z,k(first cell) is the charge that unit field k puts on face node b (psi_k = 0 on
     * the face), and phi_b = sum_{i >= b} E_r(i) dr the potential of the face, from the
     * live E_r and zero at the outer wall. Summed by parts, this is sum_i w_k(i) E_r(i) on
     * the face edges, with w_k(i) = dr sum_{b <= i} q_kb, kept in a field with the layout
     * of E_r (zero off the face rows) and filled once. Zero without voltage-mode faces. */
    std::vector<amrex::Real> DriveCharge (WarpX& warpx, int n)
    {
        using ablastr::fields::Direction;
        std::vector<amrex::Real> charge(n, 0._rt);
        auto const faces = GetFaces(warpx);
        if (faces[0].type != ZFace::Voltage && faces[1].type != ZFace::Voltage) {
            return charge;
        }
        auto const& er = *warpx.m_fields.get(warpx::fields::FieldType::Efield_fp,
                                             Direction{0}, lev);
        for (int k = 0; k < n; ++k) {
            if (!warpx.m_fields.has(DriveWeightName(k), lev)) {
                warpx.m_fields.alloc_init(DriveWeightName(k), lev, er.boxArray(),
                                          er.DistributionMap(), 1, amrex::IntVect(0), 0._rt);
                FillDriveWeight(warpx, faces, k, *warpx.m_fields.get(DriveWeightName(k), lev));
            }
            auto const& w = *warpx.m_fields.get(DriveWeightName(k), lev);
            // Only the face rows are nonzero, and each face edge is in one box
            amrex::ReduceOps<amrex::ReduceOpSum> op;
            amrex::ReduceData<amrex::Real> data(op);
            for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
                auto const wa = w.const_array(mfi);
                auto const e = er.const_array(mfi);
                op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int kk)
                    -> amrex::GpuTuple<amrex::Real>
                {
                    return {wa(i,j,kk) * e(i,j,kk)};
                });
            }
            charge[k] = amrex::get<0>(data.value());
            amrex::ParallelDescriptor::ReduceRealSum(charge[k]);
        }
        return charge;
    }
}

std::vector<amrex::Real> GaussCharge (int n, std::string const& efield_name)
{
    auto& warpx = WarpX::GetInstance();
    return GaussChargeOf(warpx, *NodalDivE(warpx, efield_name), n);
}

// C is measured with the observer itself (column k = charges read for E_k) rather
// than computed from psi: then V = C^-1 Q is exact for any combination of unit
// fields, so the readback after a correction is the target to roundoff.
std::vector<std::vector<amrex::Real>> CapacitanceMatrix (int n)
{
    // With field pairing (see ChargeState), the observer also reads eps0 psi^T V div E on
    // free nodes, which for a unit field is its (tiny) solve residual. Calibrating with
    // the same observer keeps the readback exact for any sum of unit fields.
    auto& warpx = WarpX::GetInstance();
    bool const field_pairing = FieldPairing(GetFaces(warpx));
    auto const& fixed = FixedNodes(warpx);
    auto const& gauss = *warpx.m_fields.get(gauss_measure, lev);
    std::vector<std::vector<amrex::Real>> cap(n, std::vector<amrex::Real>(n));
    for (int k = 0; k < n; ++k) {
        auto const div_e = NodalDivE(warpx, EFieldName(k));
        auto const column = GaussChargeOf(warpx, *div_e, n);
        for (int j = 0; j < n; ++j) {
            cap[j][k] = column[j];
            if (field_pairing) {
                cap[j][k] += PhysConst::epsilon_0 * Integrate(
                    *div_e, *warpx.m_fields.get(PhiName(j), lev), gauss, &fixed, false);
            }
        }
    }
    return cap;
}

std::pair<std::vector<amrex::Real>, std::vector<amrex::Real>>
ChargeState (int n)
{
    auto& warpx = WarpX::GetInstance();
    // Gauss charge of the live field on each conductor's fixed nodes
    auto const div_e = NodalDivE(warpx, "Efield_fp");
    auto charge = GaussChargeOf(warpx, *div_e, n);
    auto const rho = DepositedRho(warpx);
    auto const& measure = *warpx.m_fields.get(rho_measure, lev);

    // With the Verboncoeur correction (the default), the axis node volume of rho
    // (1/3) differs from that of div E (1/4). On fixed axis nodes this cancels
    // between Q and C; for charge on free axis nodes it is not verified, so such
    // charge aborts the run (workaround: boundary.verboncoeur_axis_correction = 0).
    if (warpx.RZAxisVolumeFactor() != 0.25_rt) {
        auto const& fixed = FixedNodes(warpx);
        amrex::ReduceOps<amrex::ReduceOpMax> op;
        amrex::ReduceData<amrex::Real> data(op);
        for (amrex::MFIter mfi(fixed); mfi.isValid(); ++mfi) {
            auto const q = rho->const_array(mfi);
            auto const f = fixed.const_array(mfi);
            op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                -> amrex::GpuTuple<amrex::Real>
            {
                return {(i == 0 && f(i,j,k) == 0._rt) ? amrex::Math::abs(q(i,j,k)) : 0._rt};
            });
        }
        amrex::Real free_axis_rho = amrex::get<0>(data.value());
        amrex::ParallelDescriptor::ReduceRealMax(free_axis_rho);
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(free_axis_rho == 0._rt,
            "The voltage clamp does not support charge on free axis nodes with the "
            "Verboncoeur axis correction");
    }

    // Field charge: subtract the particle charge on the fixed nodes (it is in div E
    // but not on the conductor surface). Grounded charge: the charge the plasma
    // induces on the conductors when all are at 0 V (Shockley-Ramo), -psi_k^T V rho.
    // With current-mode faces, particles absorbed there leave charge in the field that no
    // particle carries. The grounded charge then pairs psi with the field's charge
    // eps0 V div E on free nodes, and with the deposited rho on fixed nodes.
    // Voltage-mode faces add the charge their potential induces (DriveCharge).
    bool const field_pairing = FieldPairing(GetFaces(warpx));
    auto const& fixed = FixedNodes(warpx);
    auto const& gauss = *warpx.m_fields.get(gauss_measure, lev);
    auto grounded = DriveCharge(warpx, n);
    for (int k = 0; k < n; ++k) {
        auto const& psi = *warpx.m_fields.get(PhiName(k), lev);
        charge[k] -= Integrate(*rho, *warpx.m_fields.get(WeightName(k), lev), measure);
        grounded[k] += field_pairing
            ? -PhysConst::epsilon_0 * Integrate(*div_e, psi, gauss, &fixed, false)
              - Integrate(*rho, psi, measure, &fixed, true)
            : -Integrate(*rho, psi, measure);
    }
    return {charge, grounded};
}

void AddUnitFields (std::vector<amrex::Real> const& dv)
{
    auto& warpx = WarpX::GetInstance();
    // E_fp += sum_k dv[k] E_k on the valid region; the unit fields are curl-free and
    // zero on frozen edges, so B and the EB-frozen E edges are unchanged.
    ablastr::fields::VectorField efield =
        warpx.m_fields.get_alldirs(warpx::fields::FieldType::Efield_fp, lev);
    for (int k = 0; k < static_cast<int>(dv.size()); ++k) {
        ablastr::fields::VectorField unit = warpx.m_fields.get_alldirs(EFieldName(k), lev);
        for (int d = 0; d < 3; ++d) {
            amrex::MultiFab::Saxpy(*efield[d], dv[k], *unit[d], 0, 0, 1, 0);
        }
    }
    // Same boundary conditions and guard-cell refresh as after a field push, so the
    // next particle gather (from Efield_aux, an alias of Efield_fp here; see
    // CheckSupported) sees the corrected field everywhere
    warpx.ApplyEfieldBoundary(lev, PatchType::fine, warpx.gett_new(lev));
    bool const nodal_sync = true; // make shared nodes of neighbouring boxes agree
    warpx.FillBoundaryE(lev, warpx.getngEB(), nodal_sync);
}

}

#endif
