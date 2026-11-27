rows: 7680 from 1 files under paper/runs/general_main.csv.gz
datasets with at least one finished row: 640/640
outcome     binary  continuous
arm                           
cf_cov         640         640
cf_x           640         640
ncf_cca        640         640
ncf_oracle     640         640
ncf_pca        640         640
ncf_x          640         640
complete (dataset, outcome) pairs: 1280 of 1280 (dropped 0 with an unfinished arm)

## Per setting: CPF vs PCA proxies, paired RMSE (strong cases)
  continuous ncf  : S8 -32% (z -10.2); HT3S -28% (z -10.2); HBIS -23% (z -8.6); HALL -17% (z -6.3); D -3% (z -1.3); HV +4% (z +1.1); HLOW -1% (z -0.7); EMOD -2% (z -1.4); MULTI -4% (z -1.9); MISS -12% (z -4.2)
  binary     ncf  : S8 -12% (z -6.7); HT3S -13% (z -7.4); HBIS -10% (z -7.8); HALL -12% (z -5.9); D -2% (z -2.2); HV +0% (z +0.1); HLOW -1% (z -0.9); EMOD +0% (z +0.3); MULTI -1% (z -1.6); MISS -3% (z -2.3)

## Oracle-gap closure, NC-CF (ncf_x -> ncf_oracle), group means
  continuous group A: CPF 81.1%  PCA 70.2%
  continuous group B: CPF 82.0%  PCA 80.7%
  binary     group A: CPF 86.6%  PCA 77.7%
  binary     group B: CPF 87.8%  PCA 87.1%

## Weak-confounding check (cases 2, 10 x D, S8): CPF vs PCA, paired RMSE
  continuous ncf_cca  : .0582 vs .0599 (-2.9%, z -1.0, n 40)
  binary     ncf_cca  : .0278 vs .0292 (-4.7%, z -2.8, n 40)

## Linear R^2 of U carried by the proxies (test rows), group means
  group A: CPF 0.691  PCA 0.616
  group B: CPF 0.745  PCA 0.735
