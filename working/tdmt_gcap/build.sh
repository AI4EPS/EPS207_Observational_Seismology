#!/bin/bash
# Fetch and compile Dreger's TDMT and Zhu's gCAP next to this script (macOS, gcc and gfortran). Nothing here is committed.
set -e
cd "$(dirname "$0")"
mkdir -p src tdmt_build gcap_build
fetch() { [ -d "src/$2" ] || git clone -q "https://github.com/$1/$2" "src/$2"; git -C "src/$2" checkout -q "$3"; }
fetch AI4EPS INVerse 089416f2aed88cc4cdf2124324588d9b167ab5c2
fetch wangliang1989 oh-my-cap c0d05b709ed3d3dd1455b7ec1a56ac7589c92fa1

cp src/INVerse/TDMT_GMT/*.{c,h,f} tdmt_build/
(cd tdmt_build
 for f in tdmt_invc_iso minvdbl correl2b readhelm fitcheck2_iso mt_plot_dat; do gcc -std=gnu89 -w -O1 -c $f.c; done
 gfortran -std=legacy -w -c mtmanip_module.f fmap_subs_new.f
 gfortran -o tdmt {tdmt_invc_iso,minvdbl,correl2b,readhelm,fitcheck2_iso,mt_plot_dat,mtmanip_module,fmap_subs_new}.o -lm)

cp src/oh-my-cap/src/gcap/*.{c,h,f} stub.c gcap_build/      # stub.c stands in for SAC's two filter routines
(cd gcap_build
 for f in cap fft Complex radiats grid3d sacio trap cap_sub nrutil jacobi eigsrt stub; do gcc -std=gnu89 -w -O2 -c $f.c; done
 gfortran -ffixed-line-length-none -O2 -w -c futterman.f
 gfortran -o cap {cap,fft,Complex,radiats,grid3d,sacio,trap,cap_sub,nrutil,jacobi,eigsrt,stub,futterman}.o -lm)
