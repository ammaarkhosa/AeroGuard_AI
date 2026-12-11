# Data provenance

A. Saxena and K. Goebel (2008), *PHM08 Challenge Data Set*, NASA Ames Research Center Prognostics Data Repository. The catalog's legacy archive responded successfully on 11 December 2026. Its README identifies the PHM08 competition and distinguishes complete training trajectories from truncated challenge observations. [NASA catalog](https://data.nasa.gov/dataset/phm-2008-challenge) · [PCoE repository, dataset 7](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

| Verified object | SHA-256 |
|---|---|
| Challenge_Data.zip | 59bedd0ffcb33b4ab89dca84d24856c6e7c801b8ba32b0579a98384b544c9f53 |
| train.txt | 14792b7ec05e3b1e23e2943f4709bb326242b3c9d11dda0b8b686c7a3b7ed27f |

The loader reads the exact train.txt member, checks its hash and checks all observations. There are 26 numeric columns, 45,918 observations, 218 engines and complete lifetimes of 128–357 cycles. The scripts reject gaps, duplicate cycle pairs, invalid IDs, nonfinite data and unexpected shapes. One engine provides one trajectory. No imputation or resampling was used.

A historical mirror also hosts PHM08. Its code was not incorporated. The downloader accepts training bytes from that source only when they match the official digest. [RUL-Net mirror](https://github.com/LahiruJayasinghe/RUL-Net)

The NASA catalog uses “other-license-specified” and links to government works guidance. Public git and the local ZIP exclude raw NASA files. The public repository contains source and aggregate evidence. Fitted artifacts and derived observations are generated locally. No additional redistribution license is asserted for the data, and the project grants no open-source license for its code.
