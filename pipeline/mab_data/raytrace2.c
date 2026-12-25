// Backward wave-ray tracing for the high-resolution field (MAB-HR): like raytrace.c, plus
//  - bottom-friction attenuation along the ray (JONSWAP, Cf = 0.038 m^2/s^3): K *= exp(-int Cf s^2/(g^2 sinh^2 kh) / cg ds)
//  - the shallowest depth the ray crossed (for a depth-limited cap on what crosses inlet shoals and bars).
//  - (2026-12-23) where the ray left the grid, so hr.py can follow it on over the regional coastline.
// Rays are launched in every direction around each start (bays and inlets receive waves from any side).
// Output per ray: status (0 offshore, 1 grid edge in deep water, 2 land, 3 grid edge in shallow water),
// compass FROM-direction offshore, energy transfer K = (c cg)_off / (c cg)_start * friction, min depth.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int NX, NY;
static float *H, *HX, *HY, *SC, *DSC;
static inline void bil(const float *F, double x, double y, double *v) {
  int j = (int)x, i = (int)y; double fx = x - j, fy = y - i; size_t o = (size_t)i * NX + j;
  *v = (F[o] * (1 - fx) + F[o + 1] * fx) * (1 - fy) + (F[o + NX] * (1 - fx) + F[o + NX + 1] * fx) * fy;
}
static inline void disp(double h, double w, double *c, double *cg) {
  const double g = 9.81; if (h < 0.05) h = 0.05;
  double x = w * sqrt(h / g), kh = w * w * h / g * pow(1 - exp(-pow(x, 2.5)), -0.4), k = kh / h;
  *c = w / k; double s = 2 * kh > 50 ? 1e30 : sinh(2 * kh); *cg = 0.5 * (1 + 2 * kh / s) * (*c);
}
#define NTAB 6001
#define DH 0.01
static float *TC, *TCG, *TDC, *TFR;
static inline void look(int a, double h, double *c, double *cg, double *dc, double *frc) {
  double u = h / DH; if (u > NTAB - 2) u = NTAB - 2; if (u < 0) u = 0; int i = (int)u; double f = u - i; size_t o = (size_t)a * NTAB + i;
  *c = TC[o] + (TC[o + 1] - TC[o]) * f; *cg = TCG[o] + (TCG[o + 1] - TCG[o]) * f; *dc = TDC[o] + (TDC[o + 1] - TDC[o]) * f; *frc = TFR[o] + (TFR[o + 1] - TFR[o]) * f;
}
static inline int curv(double x, double y, double phi, int a, double *k, double *h, double *frc) {
  double hx, hy, c, cg, dcdh; bil(H, x, y, h); if (*h < 0.3) return 0;
  bil(HX, x, y, &hx); bil(HY, x, y, &hy); look(a, *h, &c, &cg, &dcdh, frc);
  int r = (int)y; double sc = SC[r], dsc = DSC[r];
  double cpx = c / sc, cx = dcdh * hx / sc, cy = dcdh * hy / sc - c * dsc / (sc * sc);
  *k = (sin(phi) * cx - cos(phi) * cy) / cpx; return 1;
}
int main(int argc, char **argv) {
  if (argc < 12) { fprintf(stderr, "usage: grid.bin NX NY starts.bin ns freqs.bin nf angles.bin na hoff out.bin\n"); return 1; }
  NX = atoi(argv[2]); NY = atoi(argv[3]); int ns = atoi(argv[5]), nf = atoi(argv[7]), na = atoi(argv[9]); double hoff = atof(argv[10]);
  size_t N = (size_t)NX * NY;
  H = malloc(N * 4); HX = malloc(N * 4); HY = malloc(N * 4); SC = malloc(NY * 4); DSC = malloc(NY * 4);
  FILE *f = fopen(argv[1], "rb"); if (fread(H, 4, N, f) != N || fread(SC, 4, NY, f) != (size_t)NY) return 2; fclose(f);
  for (int i = 0; i < NY; i++) DSC[i] = 0.5f * (SC[i < NY - 1 ? i + 1 : i] - SC[i > 0 ? i - 1 : i]);
  for (int i = 0; i < NY; i++) for (int j = 0; j < NX; j++) {
    size_t o = (size_t)i * NX + j;
    HX[o] = 0.5f * (H[i * (size_t)NX + (j < NX - 1 ? j + 1 : j)] - H[i * (size_t)NX + (j > 0 ? j - 1 : j)]);
    HY[o] = 0.5f * (H[(size_t)(i < NY - 1 ? i + 1 : i) * NX + j] - H[(size_t)(i > 0 ? i - 1 : i) * NX + j]);
  }
  double *st = malloc((size_t)ns * 3 * 8); f = fopen(argv[4], "rb"); if (fread(st, 8, (size_t)ns * 3, f) != (size_t)ns * 3) return 3; fclose(f);
  float *fr = malloc(nf * 4); f = fopen(argv[6], "rb"); if (fread(fr, 4, nf, f) != (size_t)nf) return 4; fclose(f);
  float *an = malloc(na * 4); f = fopen(argv[8], "rb"); if (fread(an, 4, na, f) != (size_t)na) return 5; fclose(f);
  const double g = 9.81, CF = 0.038;
  TC = malloc((size_t)nf * NTAB * 4); TCG = malloc((size_t)nf * NTAB * 4); TDC = malloc((size_t)nf * NTAB * 4); TFR = malloc((size_t)nf * NTAB * 4);
  for (int a = 0; a < nf; a++) { double w = 2 * M_PI * fr[a];
    for (int i = 0; i < NTAB; i++) { double h = fmax(i * DH, 0.05), c, cg, c2, cg2, c1, cg1; disp(h, w, &c, &cg); disp(h + 0.005, w, &c2, &cg2); disp(fmax(h - 0.005, 0.045), w, &c1, &cg1);
      size_t o = (size_t)a * NTAB + i; TC[o] = c; TCG[o] = cg; TDC[o] = (c2 - c1) / (h + 0.005 - fmax(h - 0.005, 0.045));
      double kh = w / c * h, sh = kh > 20 ? 1e17 : sinh(kh); TFR[o] = (float)(CF * w * w / (g * g * sh * sh) / cg); } }   // friction decay per metre
  size_t nr = (size_t)ns * nf * na;
  uint8_t *ost = calloc(nr, 1); float *odir = calloc(nr, 4), *ok_ = calloc(nr, 4), *ohm = calloc(nr, 4), *ox = calloc(nr, 4), *oy = calloc(nr, 4);
  #pragma omp parallel for schedule(dynamic, 8)
  for (int s = 0; s < ns; s++) {
    for (int a = 0; a < nf; a++) {
      for (int b = 0; b < na; b++) {
        size_t id = ((size_t)s * nf + a) * na + b;
        double x = st[3 * s], y = st[3 * s + 1], phi = st[3 * s + 2] + an[b], h0, c0, cg0, k1, k2, h, fr1, fr2, dd;
        bil(H, x, y, &h0); double hstart = h0; if (h0 < 1) h0 = 1; look(a, h0, &c0, &cg0, &dd, &fr1);
        int status = 4; double hend = h0, hmin = hstart, fint = 0;
        for (int step = 0; step < 12000; step++) {
          if (x < 1 || x > NX - 2 || y < 1 || y > NY - 2) { status = (hend >= 12) ? 1 : 3; break; }
          if (!curv(x, y, phi, a, &k1, &h, &fr1)) { status = 2; break; }
          hend = h; if (h < hmin) hmin = h; if (h >= hoff) { status = 0; break; }
          double dsm = fmin(fmax(0.6 * h, 5.0), 100.0), ds = dsm / SC[(int)y];
          double xm = x + 0.5 * ds * cos(phi), ym = y + 0.5 * ds * sin(phi), pm = phi + 0.5 * ds * k1;
          if (xm < 1 || xm > NX - 2 || ym < 1 || ym > NY - 2) { status = (h >= 12) ? 1 : 3; break; }
          if (!curv(xm, ym, pm, a, &k2, &h, &fr2)) { status = 2; break; }
          fint += fr2 * dsm; if (fint > 30) { status = 2; break; }   // fully damped: treat as blocked
          x += ds * cos(pm); y += ds * sin(pm); phi += ds * k2;
        }
        double ce, cge, frc; look(a, hend, &ce, &cge, &dd, &frc);
        ost[id] = status; ok_[id] = (float)((ce * cge) / (c0 * cg0) * exp(-fint)); ohm[id] = (float)hmin; ox[id] = (float)x; oy[id] = (float)y;
        double az = atan2(cos(phi), -sin(phi)) * 180 / M_PI; if (az < 0) az += 360; odir[id] = (float)az;
      }
    }
  }
  f = fopen(argv[11], "wb"); fwrite(ost, 1, nr, f); fwrite(odir, 4, nr, f); fwrite(ok_, 4, nr, f); fwrite(ohm, 4, nr, f); fwrite(ox, 4, nr, f); fwrite(oy, 4, nr, f); fclose(f);
  return 0;
}
