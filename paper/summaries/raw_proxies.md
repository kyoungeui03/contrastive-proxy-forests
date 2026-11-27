### survival (NC-CSF)
== RMST
  S8: datasets per arm cpf_cca 60, nccsf 60, nccsf_dict 60, nccsf_oracle 60
    NC-CSF PCA (8 + 8)          RMSE 0.0440 vs CPF 0.0341  +29.2%  z=+9.3  (n=60)
    NC-CSF Raw, uncompressed    RMSE 0.0987 vs CPF 0.0341  +189.7%  z=+10.9  (n=60)
    NC-CSF True $U$             RMSE 0.0248 vs CPF 0.0341  -27.1%  z=-7.8  (n=60)
  D: datasets per arm cpf_cca 60, nccsf 60, nccsf_dict 60, nccsf_oracle 60
    NC-CSF PCA (8 + 8)          RMSE 0.0301 vs CPF 0.0295  +2.0%  z=+1.5  (n=60)
    NC-CSF Raw, uncompressed    RMSE 0.0911 vs CPF 0.0295  +208.7%  z=+12.3  (n=60)
    NC-CSF True $U$             RMSE 0.0234 vs CPF 0.0295  -20.7%  z=-8.3  (n=60)
== survival.probability
  S8: datasets per arm cpf_cca 60, nccsf 60, nccsf_dict 60, nccsf_oracle 60
    NC-CSF PCA (8 + 8)          RMSE 0.0782 vs CPF 0.0648  +20.7%  z=+10.1  (n=60)
    NC-CSF Raw, uncompressed    RMSE 0.2702 vs CPF 0.0648  +317.1%  z=+15.2  (n=60)
    NC-CSF True $U$             RMSE 0.0485 vs CPF 0.0648  -25.2%  z=-7.7  (n=60)
  D: datasets per arm cpf_cca 60, nccsf 60, nccsf_dict 60, nccsf_oracle 60
    NC-CSF PCA (8 + 8)          RMSE 0.0585 vs CPF 0.0587  -0.2%  z=-0.2  (n=60)
    NC-CSF Raw, uncompressed    RMSE 0.2579 vs CPF 0.0587  +339.5%  z=+15.3  (n=60)
    NC-CSF True $U$             RMSE 0.0480 vs CPF 0.0587  -18.1%  z=-7.6  (n=60)
### continuous / binary (NC-CF)
== continuous
  S8: datasets per arm ncf_cca 60, ncf_dict 60, ncf_oracle 60, ncf_pca 60, ncf_x 60
    NC-CF  PCA (8 + 8)          RMSE 0.1846 vs CPF 0.1250  +47.6%  z=+10.1  (n=60)
    NC-CF  Raw, uncompressed    RMSE 0.1679 vs CPF 0.1250  +34.3%  z=+2.4  (n=60)
    NC-CF  True $U$             RMSE 0.0770 vs CPF 0.1250  -38.4%  z=-5.1  (n=60)
  D: datasets per arm ncf_cca 60, ncf_dict 60, ncf_oracle 60, ncf_pca 60, ncf_x 60
    NC-CF  PCA (8 + 8)          RMSE 0.0958 vs CPF 0.0922  +3.9%  z=+1.4  (n=60)
    NC-CF  Raw, uncompressed    RMSE 0.1115 vs CPF 0.0922  +20.9%  z=+2.1  (n=60)
    NC-CF  True $U$             RMSE 0.0816 vs CPF 0.0922  -11.5%  z=-2.3  (n=60)
== binary
  S8: datasets per arm ncf_cca 60, ncf_dict 60, ncf_oracle 60, ncf_pca 60, ncf_x 60
    NC-CF  PCA (8 + 8)          RMSE 0.0498 vs CPF 0.0438  +13.7%  z=+6.4  (n=60)
    NC-CF  Raw, uncompressed    RMSE 0.0517 vs CPF 0.0438  +18.0%  z=+2.9  (n=60)
    NC-CF  True $U$             RMSE 0.0404 vs CPF 0.0438  -7.9%  z=-3.1  (n=60)
  D: datasets per arm ncf_cca 60, ncf_dict 60, ncf_oracle 60, ncf_pca 60, ncf_x 60
    NC-CF  PCA (8 + 8)          RMSE 0.0423 vs CPF 0.0415  +1.9%  z=+2.3  (n=60)
    NC-CF  Raw, uncompressed    RMSE 0.0454 vs CPF 0.0415  +9.3%  z=+2.7  (n=60)
    NC-CF  True $U$             RMSE 0.0418 vs CPF 0.0415  +0.8%  z=+0.3  (n=60)
