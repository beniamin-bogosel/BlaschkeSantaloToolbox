// Voronoi cells restricted to a rectangle, with exact polygon integrals,
// using Geogram's 2D Delaunay triangulation (https://github.com/BrunoLevy/geogram).
//
// Same algorithm as bscvt/voronoi.py (see the docstring there):
//   1. Delaunay of the points; a point is mirrored across a side of the box if
//      a circumcentre of an incident (non-flat) triangle lies beyond that side,
//      or if it is a convex-hull vertex (then across all sides);
//   2. Delaunay of the points and the selected mirror images; the cell of an
//      original point is the polygon of the circumcentres of the triangles
//      around it, obtained by walking around the vertex with the adjacency.
//
// C interface (loaded with ctypes):
//   int bscvt_clipped_voronoi(int n, const double* pts, const double* box,
//                             double* area, double* S, double* E);
//   pts: n x 2 (distinct points), box = (x0, x1, y0, y1).
//   Output per point i: area[i] = |V_i|, S[2i..2i+1] = int_{V_i} (x - y_i),
//   E[i] = int_{V_i} |x - y_i|^2.  Returns 0 on success, < 0 on failure
//   (the caller then falls back to the pure Python implementation).

#include <geogram/basic/common.h>
#include <geogram/basic/command_line.h>
#include <geogram/basic/command_line_args.h>
#include <geogram/basic/logger.h>
#include <geogram/delaunay/delaunay.h>
#include <geogram/numerics/predicates.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <array>
#include <vector>

using namespace GEO;

namespace {

std::once_flag init_flag;

void init_geogram() {
    std::call_once(init_flag, []() {
        GEO::initialize(0);
        CmdLine::import_arg_group("standard");
        CmdLine::import_arg_group("algo");
        Logger::instance()->set_quiet(true);
    });
}

struct Tri {
    Delaunay_var del;
    index_t nt = 0;
    const signed_index_t* c2v = nullptr;
};

bool triangulate(const std::vector<double>& P, Tri& T) {
    index_t n = index_t(P.size() / 2);
    T.del = Delaunay::create(2, "BDEL2d");
    T.del->set_vertices(n, P.data());
    T.nt = T.del->nb_cells();
    // geogram 1.8: const signed_index_t*, >= 1.9: const index_t* (same bits)
    T.c2v = reinterpret_cast<const signed_index_t*>(T.del->cell_to_v());
    return T.nt > 0;
}

// adjacent triangle across edge lf, or -1 on the border
// (geogram 1.8 returns -1, geogram >= 1.9 returns NO_INDEX = index_t(-1))
inline signed_index_t adjacent(const Tri& T, index_t c, index_t lf) {
    return signed_index_t(T.del->cell_adjacent(c, lf));
}

inline index_t local_index(const Tri& T, index_t c, signed_index_t v) {
    for (index_t k = 0; k < 3; ++k) {
        if (T.c2v[3 * c + k] == v) return k;
    }
    return index_t(-1);
}

inline void circumcenter(const double* a, const double* b, const double* c,
                         double* out) {
    double bx = b[0] - a[0], by = b[1] - a[1];
    double cx = c[0] - a[0], cy = c[1] - a[1];
    double d = 2.0 * (bx * cy - by * cx);
    double b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
    out[0] = a[0] + (cy * b2 - by * c2) / d;
    out[1] = a[1] + (bx * c2 - cx * b2) / d;
}

// Circumcenter of the triangle (v0, v1, v2) of the point array P, computed
// with the vertices in increasing index order, so that the result does not
// depend on how the triangulation stores the triangle (bitwise reproducible
// results: Geogram's vertex order and triangle numbering may differ between
// runs).
inline void circumcenter_sorted(const double* P, const signed_index_t* v,
                                double* out) {
    signed_index_t a = v[0], b = v[1], c = v[2];
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    circumcenter(P + 2 * a, P + 2 * b, P + 2 * c, out);
}

// key of a triangle independent of its storage: its sorted vertex indices
inline std::array<signed_index_t, 3> tri_key(const signed_index_t* v) {
    std::array<signed_index_t, 3> k = {v[0], v[1], v[2]};
    std::sort(k.begin(), k.end());
    return k;
}

}  // namespace

namespace {

// Step 1: mirror flags from the Delaunay triangulation of the points alone.
void compute_sides(index_t n, const double* pts, const double* box,
                   unsigned char* side) {
    const double x0 = box[0], x1 = box[1], y0 = box[2], y1 = box[3];
    const double tol = 1e-9 * std::max(x1 - x0, y1 - y0);
    std::fill(side, side + n, (unsigned char)0);
    bool all = (n < 4);
    if (!all) {
        std::vector<double> U(pts, pts + 2 * n);
        Tri T;
        if (!triangulate(U, T)) {
            all = true;
        } else {
            index_t nonflat = 0;
            for (index_t t = 0; t < T.nt; ++t) {
                const signed_index_t* v = T.c2v + 3 * t;
                const double* a = pts + 2 * v[0];
                const double* b = pts + 2 * v[1];
                const double* c = pts + 2 * v[2];
                // hull edges: no adjacent triangle -> both vertices on hull
                for (index_t e = 0; e < 3; ++e) {
                    if (adjacent(T, t, e) < 0) {
                        side[v[(e + 1) % 3]] = 15;
                        side[v[(e + 2) % 3]] = 15;
                    }
                }
                if (PCK::orient_2d(a, b, c) == ZERO) continue;  // flat
                ++nonflat;
                double cc[2];
                circumcenter_sorted(pts, v, cc);
                unsigned char m = 0;
                if (cc[0] <= x0 + tol) m |= 1;
                if (cc[0] >= x1 - tol) m |= 2;
                if (cc[1] <= y0 + tol) m |= 4;
                if (cc[1] >= y1 - tol) m |= 8;
                if (m) {
                    side[v[0]] |= m;
                    side[v[1]] |= m;
                    side[v[2]] |= m;
                }
            }
            if (nonflat == 0) all = true;   // collinear input
        }
    }
    if (all) std::fill(side, side + n, (unsigned char)15);
}

// Step 2: triangulate with mirror images and integrate the cells.
// Returns 0 on success, 1 if some mirror flags were missing (side updated,
// call again), < 0 on failure.
int cells(index_t n, const double* pts, const double* box, unsigned char* side,
          double* area, double* S, double* E) {
    const double x0 = box[0], x1 = box[1], y0 = box[2], y1 = box[3];
    const double tol = 1e-9 * std::max(x1 - x0, y1 - y0);
    std::vector<double> P(pts, pts + 2 * n);
    P.reserve(2 * n * 3);
    for (index_t i = 0; i < n; ++i) {
        const double x = pts[2 * i], y = pts[2 * i + 1];
        if (side[i] & 1) { P.push_back(2 * x0 - x); P.push_back(y); }
        if (side[i] & 2) { P.push_back(2 * x1 - x); P.push_back(y); }
        if (side[i] & 4) { P.push_back(x); P.push_back(2 * y0 - y); }
        if (side[i] & 8) { P.push_back(x); P.push_back(2 * y1 - y); }
    }
    Tri T;
    if (!triangulate(P, T)) return -2;

    std::vector<signed_index_t> v2c(n, -1);
    for (index_t t = 0; t < T.nt; ++t) {
        for (index_t k = 0; k < 3; ++k) {
            signed_index_t v = T.c2v[3 * t + k];
            if (v < signed_index_t(n)) v2c[v] = signed_index_t(t);
        }
    }

    bool missing = false;
    std::vector<double> poly, walk;
    std::vector<std::array<signed_index_t, 3>> keys;
    for (index_t i = 0; i < n; ++i) {
        signed_index_t c0 = v2c[i];
        if (c0 < 0) return -4;                 // vertex not triangulated
        const double yx = P[2 * i], yy = P[2 * i + 1];
        walk.clear();
        keys.clear();
        signed_index_t c = c0;
        index_t guard = 0;
        unsigned char need = 0;
        bool open = false;
        do {
            const signed_index_t* v = T.c2v + 3 * c;
            const double* a = P.data() + 2 * v[0];
            const double* b = P.data() + 2 * v[1];
            const double* cq = P.data() + 2 * v[2];
            if (PCK::orient_2d(a, b, cq) == ZERO) { open = true; break; }
            double cc[2];
            circumcenter_sorted(P.data(), v, cc);
            if (cc[0] <= x0 + tol) need |= 1;
            if (cc[0] >= x1 - tol) need |= 2;
            if (cc[1] <= y0 + tol) need |= 4;
            if (cc[1] >= y1 - tol) need |= 8;
            walk.push_back(cc[0] - yx);
            walk.push_back(cc[1] - yy);
            keys.push_back(tri_key(v));
            index_t lv = local_index(T, index_t(c), signed_index_t(i));
            signed_index_t cn = adjacent(T, index_t(c), (lv + 1) % 3);
            if (cn < 0) { open = true; break; }    // unbounded cell
            c = cn;
            if (++guard > 100000) return -7;
        } while (c != c0);
        if (open) need = 15;
        if (need & ~side[i]) {                     // a needed mirror is absent
            side[i] |= need;
            missing = true;
            continue;
        }
        if (missing) continue;                     // results discarded anyway

        // start the polygon at the triangle with the smallest key (the walk
        // direction is fixed by the orientation of the triangles), so that
        // the sums are evaluated in the same order in every run
        const index_t k = index_t(walk.size() / 2);
        const index_t s0 = index_t(std::min_element(keys.begin(), keys.end()) - keys.begin());
        poly.resize(walk.size());
        for (index_t j = 0; j < k; ++j) {
            const index_t jj = (s0 + j) % k;
            poly[2 * j] = walk[2 * jj];
            poly[2 * j + 1] = walk[2 * jj + 1];
        }
        double A = 0, Sx = 0, Sy = 0, Ixx = 0, Iyy = 0;
        for (index_t j = 0; j < k; ++j) {
            const double vx = poly[2 * j], vy = poly[2 * j + 1];
            const index_t jn = (j + 1 == k) ? 0 : j + 1;
            const double wx = poly[2 * jn], wy = poly[2 * jn + 1];
            const double cr = vx * wy - wx * vy;
            A += cr;
            Sx += (vx + wx) * cr;
            Sy += (vy + wy) * cr;
            Ixx += (vx * vx + vx * wx + wx * wx) * cr;
            Iyy += (vy * vy + vy * wy + wy * wy) * cr;
        }
        const double sgn = (A < 0) ? -1.0 : 1.0;   // orientation of the walk
        area[i] = sgn * 0.5 * A;
        S[2 * i] = sgn * Sx / 6.0;
        S[2 * i + 1] = sgn * Sy / 6.0;
        E[i] = sgn * (Ixx + Iyy) / 12.0;
    }
    return missing ? 1 : 0;
}

}  // namespace

extern "C" {

int bscvt_native_version() { return 2; }

// flags: optional (may be NULL) per-point mirror flags (bit k = mirror across
// side k of (x0, x1, y0, y1)). If use_flags != 0 they are used as the initial
// guess (the first triangulation is skipped); on return they hold the flags
// actually used, so that they can be passed to the next call.
int bscvt_clipped_voronoi_flags(int n_in, const double* pts, const double* box,
                                double* area, double* S, double* E,
                                unsigned char* flags, int use_flags) {
    try {
        init_geogram();
        const index_t n = index_t(n_in);
        std::vector<unsigned char> local;
        unsigned char* side = flags;
        if (side == nullptr) {
            local.resize(n);
            side = local.data();
            use_flags = 0;
        }
        if (!use_flags) compute_sides(n, pts, box, side);
        for (int attempt = 0; attempt < 4; ++attempt) {
            int code = cells(n, pts, box, side, area, S, E);
            if (code <= 0) return code;
        }
        // fall back to the full computation
        compute_sides(n, pts, box, side);
        int code = cells(n, pts, box, side, area, S, E);
        return code == 0 ? 0 : -8;
    } catch (...) {
        return -100;
    }
}

int bscvt_clipped_voronoi(int n_in, const double* pts, const double* box,
                          double* area, double* S, double* E) {
    return bscvt_clipped_voronoi_flags(n_in, pts, box, area, S, E, nullptr, 0);
}

}  // extern "C"
