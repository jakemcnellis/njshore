// Upwind fetch over the gridded bathymetry: for each point and compass direction (the direction the wind comes FROM),
// march upwind until land (depth < 0.3 m), the grid edge or MAXD metres. Output per (point, direction):
// fetch in metres (negated when the line leaves the grid over water: open water, so the regional wave model covers it)
// and the mean depth along the fetch.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  if (argc < 8) { fprintf(stderr, "usage: grid.bin NX NY pts.bin npts ndir out.bin [maxd]\n"); return 1; }
  int NX = atoi(argv[2]), NY = atoi(argv[3]), np_ = atoi(argv[5]), nd = atoi(argv[6]); double maxd = argc > 8 ? atof(argv[8]) : 40000;
  size_t N = (size_t)NX * NY; float *H = malloc(N * 4), *SC = malloc(NY * 4);
  FILE *f = fopen(argv[1], "rb"); if (fread(H, 4, N, f) != N || fread(SC, 4, NY, f) != (size_t)NY) return 2; fclose(f);
  double *P = malloc((size_t)np_ * 2 * 8); f = fopen(argv[4], "rb"); if (fread(P, 8, (size_t)np_ * 2, f) != (size_t)np_ * 2) return 3; fclose(f);
  float *OF = malloc((size_t)np_ * nd * 4), *OD = malloc((size_t)np_ * nd * 4);
  #pragma omp parallel for schedule(dynamic, 64)
  for (int p = 0; p < np_; p++) {
    for (int d = 0; d < nd; d++) {
      double az = 2 * M_PI * d / nd, ux = sin(az), uy = -cos(az), x = P[2 * p], y = P[2 * p + 1], dist = 0, dsum = 0; int n = 0, open = 0;
      while (dist < maxd) {
        double sc = SC[(int)fmin(fmax(y, 0), NY - 1)], stepm = 30.0, st = stepm / sc;
        x += ux * st; y += uy * st; dist += stepm;
        if (x < 0 || y < 0 || x > NX - 1 || y > NY - 1) { open = 1; break; }
        float h = H[(size_t)(int)y * NX + (int)x];
        if (h < 0.3f) break;
        dsum += h; n++;
      }
      if (dist >= maxd) open = 1;
      OF[(size_t)p * nd + d] = (float)(open ? -dist : dist); OD[(size_t)p * nd + d] = n ? (float)(dsum / n) : 0.3f;
    }
  }
  f = fopen(argv[7], "wb"); fwrite(OF, 4, (size_t)np_ * nd, f); fwrite(OD, 4, (size_t)np_ * nd, f); fclose(f);
  return 0;
}
