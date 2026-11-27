# Synthetic sweeps and representation baselines, from paper

## Other representation learners and full-feature adjustment (plan paper11)
complete datasets: 700/700
  RMST                 group A  nccsf        RMSE .0452 vs CPF .0374  (+20.8% vs CPF, z=15.3, n=260)
  RMST                 group B  nccsf        RMSE .0356 vs CPF .0346  (+2.9% vs CPF, z=5.2, n=440)
  RMST                 group A  nccsf_pls    RMSE .0438 vs CPF .0374  (+17.1% vs CPF, z=12.1, n=260)
  RMST                 group B  nccsf_pls    RMSE .0345 vs CPF .0346  (-0.2% vs CPF, z=-0.5, n=440)
  RMST                 group A  nccsf_dcca   RMSE .0430 vs CPF .0374  (+14.9% vs CPF, z=10.3, n=260)
  RMST                 group B  nccsf_dcca   RMSE .0356 vs CPF .0346  (+2.8% vs CPF, z=5.4, n=440)
  RMST                 group A  nccsf_embed  RMSE .0562 vs CPF .0374  (+50.1% vs CPF, z=18.3, n=260)
  RMST                 group B  nccsf_embed  RMSE .0377 vs CPF .0346  (+9.0% vs CPF, z=13.5, n=440)
  RMST                 group A  grf_full     RMSE .0487 vs CPF .0374  (+30.1% vs CPF, z=7.5, n=260)
  RMST                 group B  grf_full     RMSE .0424 vs CPF .0346  (+22.4% vs CPF, z=9.7, n=440)
  survival.probability group A  nccsf        RMSE .0803 vs CPF .0703  (+14.3% vs CPF, z=15.8, n=260)
  survival.probability group B  nccsf        RMSE .0679 vs CPF .0664  (+2.3% vs CPF, z=4.9, n=440)
  survival.probability group A  nccsf_pls    RMSE .0779 vs CPF .0703  (+10.8% vs CPF, z=12.2, n=260)
  survival.probability group B  nccsf_pls    RMSE .0667 vs CPF .0664  (+0.5% vs CPF, z=1.2, n=440)
  survival.probability group A  nccsf_dcca   RMSE .0776 vs CPF .0703  (+10.4% vs CPF, z=10.7, n=260)
  survival.probability group B  nccsf_dcca   RMSE .0682 vs CPF .0664  (+2.7% vs CPF, z=6.0, n=440)
  survival.probability group A  nccsf_embed  RMSE .0955 vs CPF .0703  (+35.9% vs CPF, z=20.7, n=260)
  survival.probability group B  nccsf_embed  RMSE .0721 vs CPF .0664  (+8.5% vs CPF, z=15.7, n=440)
  survival.probability group A  grf_full     RMSE .0946 vs CPF .0703  (+34.6% vs CPF, z=13.0, n=260)
  survival.probability group B  grf_full     RMSE .0859 vs CPF .0664  (+29.4% vs CPF, z=18.1, n=440)

## B1: style sweep (phase transition)
  style x0     RMST                 CPF .0318  NC-CSF .0317  (+0.5%, z=0.3)  gap closed CPF 87% / PCA 87%  R2(U) CCA 0.85 / PCA 0.85  n=60
  style x0     survival.probability CPF .0650  NC-CSF .0656  (-1.0%, z=-0.6)  gap closed CPF 84% / PCA 83%  R2(U) CCA 0.85 / PCA 0.85  n=60
  style x0.25  RMST                 CPF .0296  NC-CSF .0306  (-3.3%, z=-2.0)  gap closed CPF 90% / PCA 89%  R2(U) CCA 0.85 / PCA 0.84  n=60
  style x0.25  survival.probability CPF .0578  NC-CSF .0599  (-3.5%, z=-2.8)  gap closed CPF 88% / PCA 86%  R2(U) CCA 0.85 / PCA 0.84  n=60
  style x0.5   RMST                 CPF .0300  NC-CSF .0324  (-7.5%, z=-4.5)  gap closed CPF 90% / PCA 86%  R2(U) CCA 0.85 / PCA 0.82  n=60
  style x0.5   survival.probability CPF .0623  NC-CSF .0651  (-4.3%, z=-3.2)  gap closed CPF 84% / PCA 81%  R2(U) CCA 0.85 / PCA 0.82  n=60
  style x1     RMST                 CPF .0302  NC-CSF .0343  (-12.1%, z=-6.2)  gap closed CPF 89% / PCA 82%  R2(U) CCA 0.84 / PCA 0.80  n=60
  style x1     survival.probability CPF .0603  NC-CSF .0648  (-6.9%, z=-5.6)  gap closed CPF 86% / PCA 81%  R2(U) CCA 0.84 / PCA 0.80  n=60
  style x2     RMST                 CPF .0303  NC-CSF .0376  (-19.2%, z=-8.7)  gap closed CPF 90% / PCA 78%  R2(U) CCA 0.82 / PCA 0.77  n=60
  style x2     survival.probability CPF .0574  NC-CSF .0661  (-13.2%, z=-8.4)  gap closed CPF 88% / PCA 78%  R2(U) CCA 0.82 / PCA 0.77  n=60
  style x4     RMST                 CPF .0333  NC-CSF .0420  (-20.7%, z=-9.1)  gap closed CPF 85% / PCA 71%  R2(U) CCA 0.79 / PCA 0.71  n=60
  style x4     survival.probability CPF .0623  NC-CSF .0753  (-17.3%, z=-10.5)  gap closed CPF 84% / PCA 69%  R2(U) CCA 0.79 / PCA 0.71  n=60
  style x8     RMST                 CPF .0333  NC-CSF .0442  (-24.8%, z=-9.1)  gap closed CPF 84% / PCA 66%  R2(U) CCA 0.75 / PCA 0.66  n=60
  style x8     survival.probability CPF .0666  NC-CSF .0810  (-17.8%, z=-8.9)  gap closed CPF 78% / PCA 62%  R2(U) CCA 0.75 / PCA 0.66  n=60
  style x16    RMST                 CPF .0361  NC-CSF .0468  (-22.8%, z=-9.4)  gap closed CPF 80% / PCA 62%  R2(U) CCA 0.72 / PCA 0.61  n=60
  style x16    survival.probability CPF .0724  NC-CSF .0858  (-15.6%, z=-7.7)  gap closed CPF 74% / PCA 59%  R2(U) CCA 0.72 / PCA 0.61  n=60

## Pool-size sweep (S8 design)
  pool    500 RMST                 CPF .0463 NC-CSF .0481 (-3.8%, z=-2.9, n=60)
  pool    500 survival.probability CPF .0825 NC-CSF .0846 (-2.5%, z=-2.2, n=60)
  pool  1,000 RMST                 CPF .0430 NC-CSF .0453 (-5.1%, z=-3.4, n=60)
  pool  1,000 survival.probability CPF .0771 NC-CSF .0803 (-4.0%, z=-3.7, n=60)
  pool  2,500 RMST                 CPF .0404 NC-CSF .0440 (-8.2%, z=-3.8, n=60)
  pool  2,500 survival.probability CPF .0744 NC-CSF .0807 (-7.7%, z=-5.3, n=60)
  pool  5,000 RMST                 CPF .0371 NC-CSF .0443 (-16.2%, z=-6.6, n=60)
  pool  5,000 survival.probability CPF .0706 NC-CSF .0810 (-12.8%, z=-6.7, n=60)
  pool 10,000 RMST                 CPF .0350 NC-CSF .0435 (-19.6%, z=-7.5, n=60)
  pool 10,000 survival.probability CPF .0677 NC-CSF .0818 (-17.3%, z=-8.5, n=60)

## d sweep (S8 and D)
  d=2   S8  RMST                 CPF .0364 NC-CSF (PCA-2) .0807 (-54.9%, z=-12.7, n=60)
  d=2   S8  survival.probability CPF .0687 NC-CSF (PCA-2) .1281 (-46.3%, z=-14.7, n=60)
  d=2   D   RMST                 CPF .0364 NC-CSF (PCA-2) .0393 (-7.4%, z=-1.5, n=60)
  d=2   D   survival.probability CPF .0694 NC-CSF (PCA-2) .0712 (-2.6%, z=-0.7, n=60)
  d=4   S8  RMST                 CPF .0336 NC-CSF (PCA-4) .0674 (-50.2%, z=-10.8, n=60)
  d=4   S8  survival.probability CPF .0644 NC-CSF (PCA-4) .1107 (-41.8%, z=-12.7, n=60)
  d=4   D   RMST                 CPF .0293 NC-CSF (PCA-4) .0328 (-10.5%, z=-5.4, n=60)
  d=4   D   survival.probability CPF .0593 NC-CSF (PCA-4) .0622 (-4.6%, z=-3.0, n=60)
  d=8   S8  RMST                 CPF .0339 NC-CSF (PCA-8) .0441 (-23.2%, z=-9.3, n=60)
  d=8   S8  survival.probability CPF .0647 NC-CSF (PCA-8) .0784 (-17.5%, z=-10.0, n=60)
  d=8   D   RMST                 CPF .0296 NC-CSF (PCA-8) .0302 (-2.0%, z=-1.7, n=60)
  d=8   D   survival.probability CPF .0592 NC-CSF (PCA-8) .0587 (+0.8%, z=0.7, n=60)
  d=16  S8  RMST                 CPF .0355 NC-CSF (PCA-16) .0440 (-19.4%, z=-8.4, n=60)
  d=16  S8  survival.probability CPF .0674 NC-CSF (PCA-16) .0784 (-14.0%, z=-7.9, n=60)
  d=16  D   RMST                 CPF .0311 NC-CSF (PCA-16) .0310 (+0.3%, z=0.3, n=60)
  d=16  D   survival.probability CPF .0608 NC-CSF (PCA-16) .0595 (+2.1%, z=1.8, n=60)
  d=32  S8  RMST                 CPF .0376 NC-CSF (PCA-32) .0450 (-16.6%, z=-7.6, n=60)
  d=32  S8  survival.probability CPF .0733 NC-CSF (PCA-32) .0823 (-11.0%, z=-6.6, n=60)
  d=32  D   RMST                 CPF .0329 NC-CSF (PCA-32) .0329 (-0.0%, z=-0.0, n=60)
  d=32  D   survival.probability CPF .0645 NC-CSF (PCA-32) .0633 (+1.9%, z=1.5, n=60)
