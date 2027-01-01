/* stormsand.c: what a storm does to one line across a New Jersey beach, hour by hour: the beach is planed down, the dune foot cut, the sandbar moved out.

   Beach and dune   Where the run of the waves reaches (Stockdon and others 2006) while the sea stands higher than this beach is used to, the sand is planed down toward a flat
                    storm slope; the dune face slides after its foot; what leaves lies down in the surf, except what goes over the top to the land side.
                    The five numbers were fitted to half of New Jersey's beaches in Hurricane Sandy (USGS lidar of the days before and after) and to the size of eight later
                    storms as the state's inspectors reported them, and tried on the other half of Sandy's beaches.
   Sandbar          Slides seaward by as much as it is told (sandsim.py: a law from satellite passes around 34 storms, tried on 10 later ones); its sand is kept, and as the sea floor
                    drops away under it, it ends up deeper.

   x runs seaward in metres, evenly spaced; z metres over NAVD88. Built with gcc for the pipeline, as WebAssembly for the page. */
#include <math.h>
#define NX 600
static double base_[NX], bump[NX], put[NX], vv[NX]; static int ww[NX];

static double wavek(double w, double h) { double a = w * w / 9.81, k = a / sqrt(tanh(a * h > 1e-9 ? a * h : 1e-9)); for (int i = 0; i < 7; i++) { double th = tanh(k * h); k -= (k * th - a) / (th + k * h * (1 - th * th)); } return k; }
/* breaking height of waves hs, tp running off degrees from straight on (Komar and Gaughan 1972) */
double ss_break(double hs, double tp, double off) { double c = cos((off > 85 ? 85 : off < -85 ? -85 : off) * .017453292519943295); if (c < .05) c = .05; double a = 1.15 * hs; return .39 * pow(9.81, .2) * pow(tp * a * a * c, .4); }
/* 2 % runup of waves h10 at 10 m depth on slope b */
double ss_runup(double h10, double tp, double b) { double w = 6.283185307179586 / tp, k = wavek(w, 10.), s2 = 20 * k < 60 ? sinh(20 * k) : 1e25, n = .5 * (1 + 20 * k / s2), H0 = h10 * sqrt(n * w / k / (9.81 * tp / 12.566370614359172)), L0 = 1.5613 * tp * tp, HL = H0 * L0;
  return b / sqrt(H0 / L0) < .3 ? .043 * sqrt(HL) : 1.1 * (.35 * b * sqrt(HL) + sqrt(HL * (.563 * b * b + .004)) / 2); }

/* the same sea floor without its bars: falling all the way out (pool adjacent rises), then smoothed over 50 m */
static void barfree(int n, double dx, const double *z, int i0, double *b) {
  int m = 0; for (int i = i0; i < n; i++) { vv[m] = z[i]; ww[m++] = 1; while (m > 1 && vv[m - 2] < vv[m - 1]) { vv[m - 2] = (vv[m - 2] * ww[m - 2] + vv[m - 1] * ww[m - 1]) / (ww[m - 2] + ww[m - 1]); ww[m - 2] += ww[m - 1]; m--; } }
  int j = i0; for (int q = 0; q < m; q++) for (int c = 0; c < ww[q]; c++) put[j++] = vv[q]; int h = (int)(25 / dx); if (h < 1) h = 1;
  for (int i = 0; i < n; i++) { if (i < i0) { b[i] = z[i]; continue; } double s = 0, w = 0; for (int d = -h; d <= h; d++) { int k = i + d; if (k < i0) k = i0; if (k > n - 1) k = n - 1; double c = .5 + .5 * cos(3.141592653589793 * d / h); s += c * put[k]; w += c; } b[i] = s / w; }
}

/* p: 0 storm slope of the beach as a share of the slope it has, 1 how fast it is planed (per hour, growing with the square of the metres the sea stands over) 2 the level m the beach is used to, 3 steepest dry sand,
   4 steepest wet sand, 5 runup factor, 6 steps an hour, 7 hours for which the beach goes on giving way after the highest water,
   8 the slope this beach has in quiet times (0: taken from the line handed in, between 0.3 and 1.8 m), 9 height a run loses for every metre it crosses beyond the
   beach face: behind a wide beach little of it is left, 10 how much weaker the run is near its end (power of the share of its height still to go; 0: 1)
   z (n) in and out; bar: metres the bar has moved seaward by each hour (0: none); fr: the bed every `every` hours; hist per hour: reach, waterline cell, sea, breaking height, runup, depth over the top */
int ss_run(int n, double dx, double *z, int nt, const double *hs, const double *tp, const double *off, const double *eta, const double *bar, const double *p, double *fr, int every, double *hist) {
  int nf = 0, sub = (int)p[6]; if (sub < 1) sub = 2; double dt = 1. / sub; if (n > NX || n < 20) return -1;
  double own = .07; { int a = -1, b = -1; for (int i = n - 1; i >= 0; i--) { if (b < 0 && z[i] > .3) b = i; if (z[i] > 1.8) { a = i; break; } } if (a >= 0 && b > a) own = (z[a] - z[b]) / ((b - a) * dx); if (p[8] > 0) own = p[8]; if (own < .03) own = .03; if (own > .12) own = .12; } double bs = p[0] * own, was = 0, mem = 0;
  if (bar) { int i0 = n - 1; while (i0 > 0 && z[i0 - 1] < 0) i0--; barfree(n, dx, z, i0, base_); for (int i = 0; i < n; i++) { bump[i] = z[i] - base_[i]; put[i] = bump[i]; } }
  for (int t = 0; t < nt; t++) {
    if (fr && t % every == 0) { for (int i = 0; i < n; i++) fr[nf * n + i] = z[i]; nf++; }
    double H = hs[t], T = tp[t], e = eta[t], hb = H > .1 && T > 1 ? ss_break(H, T, off[t]) : 0, zr = e, R = 0, zc = -99; int iw = n;
    if (bar && fabs(bar[t] - was) > .05) {      /* ---- the bar, moved as a whole */
      for (int i = 0; i < n; i++) { double u = i - bar[t] / dx, v = 0; if (u > 0) { int a = (int)u; double f = u - a; if (a < n - 1) v = bump[a] * (1 - f) + bump[a + 1] * f; } z[i] += v - put[i]; put[i] = v; } was = bar[t]; }
    for (int r = 0; r < sub; r++) {
      iw = n; for (int i = n - 1; i >= 0; i--) { if (e - z[i] <= .08) break; iw = i; }
      if (iw > n - 6 || iw < 2) break;
      if (H > .3 && T > 1) {
        int a = iw - 1, b = iw + (int)(10 / dx) < n ? iw + (int)(10 / dx) : n - 1; while (a > 0 && z[a] < e + 1.2 && (iw - a) * dx < 60) a--; double bf = (z[a] - z[b]) / ((b - a) * dx); if (bf < .02) bf = .02; if (bf > .10) bf = .10;
        R = ss_runup(H, T, bf) * p[5]; zr = e + R; zc = -99; int ic = 0; for (int i = iw - 1; i >= 0; i--) if (z[i] > zc) { zc = z[i]; ic = i; } double Lf = R / bf, tr = (iw - ic) * dx - Lf; if (tr > 0) zc += p[9] * tr;
        double gone = 0, up = e - p[2]; int top = iw; if (up < 0) up = 0; if (up > 2) up = 2; mem *= p[7] > .5 ? exp(-dt / p[7]) : 0; if (mem < up) mem = up; double f = dt * p[1] * mem * mem * (hb / 3 > 1.5 ? 1.5 : hb / 3);
        if (f > 0) for (int i = iw - 1; i >= 0; i--) { double L = (iw - i) * dx - Lf, zi = zr - (L > 0 ? p[9] * L : 0); if (z[i] >= zi || zi <= e + .05) break; top = i; double zt = e + bs * (iw - i) * dx, d = z[i] - zt; if (d <= 0) continue; double g = (zi - z[i]) / (zi - e); g = g < 0 ? 0 : g > 1 ? 1 : g; if (p[10] > 0) g = pow(g, p[10]); double c = f * g; if (c > .5) c = .5; z[i] -= c * d; gone += c * d; }
        for (int k = 0; k < 40; k++) { int any = 0; for (int i = top < n - 2 ? top + 2 : n - 2; i > 0; i--) { double d = z[i - 1] - z[i] - p[3] * dx; if (d > 1e-3) { z[i - 1] -= d / 2; z[i] += d / 2; any = 1; } } if (!any) break; }      /* the face above slides after the foot */
        if (gone > 0) { int m = iw; double W = 0; while (m < n - 1 && e - z[m] < .8 * hb) m++; if (m < iw + 4) m = iw + 4 < n - 1 ? iw + 4 : n - 1; for (int i = iw; i < m; i++) W += 1 - (double)(i - iw) / (m - iw); if (W > 0) for (int i = iw; i < m; i++) z[i] += gone * (1 - (double)(i - iw) / (m - iw)) / W; }      /* and lies down in the surf */
      }
      for (int k = 0; k < 3; k++) for (int i = iw > 1 ? iw : 1; i < n - 1; i++) { double d = z[i] - z[i + 1], c = p[4] * dx; if (d > c) { double m = .5 * (d - c); z[i] -= m * .5; z[i + 1] += m * .5; } else if (d < -c) { double m = .5 * (-d - c); z[i] += m * .5; z[i + 1] -= m * .5; } }
    }
    if (hist) { double *o = hist + 6 * t; o[0] = zr; o[1] = iw; o[2] = e; o[3] = hb; o[4] = R; o[5] = zr > zc && zc > -99 ? zr - zc : 0; }
  }
  if (fr) { for (int i = 0; i < n; i++) fr[nf * n + i] = z[i]; nf++; }
  return nf;
}
