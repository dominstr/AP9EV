# Závěrečné porovnání algoritmů

Funkce f14, f15 a f20 byly vyhodnoceny pro 31 běhů pro každý z 11 algoritmů.\
U všech variant nastává strmý pokles hodnoty účelové funkce v úvodní fázi optimalizace, poté se křivky začnou ustalovat.\
Žádný algoritmus nedosáhl rozdílu od optima menšího než 10<sup>-8</sup>.\
Hlavním problémem mnoha algoritmů byla předčasná konvergence v lokálních optimech.\
U všech funkcí je patrné, že stejný typ algoritmu, jen s jinou strategií, může dosahovat zcela rozdílných výsledků.\
Soustředění na nejlepší řešení DE best/1 vedlo na všech třech funkcích k nejslabším výsledkům\
Zatímco samoadaptivní DE jDE a explorativnější DE rand/1 si vedly mnohem lépe.

## GNBG-f14
| Function   | Algorithm                          |        Mean |    Std.Dev. |      Median |        Min. |        Max. |
|:-----------|:-----------------------------------|------------:|------------:|------------:|------------:|------------:|
| GNBG-f14   | GA Real (Gaussian)                 | 17564.5     | 4583.51     | 18105.7     |  7486.05     | 27414.4     |
| GNBG-f14   | GA Real (Uniform)                  |  7387.48    | 2619.84     |  6852.19    |  2909.88     | 13303.1     |
| GNBG-f14   | DE rand/1                          |  3672.52    | 1497.66     |  3308.7     |   819.708    |  6851.04    |
| GNBG-f14   | DE best/1                          | 18632       | 4163.25     | 18283.8     | 11236.2      | 28704.4     |
| GNBG-f14   | DE jDE                             |  1619.48    | 1371.43     |  1170.77    |   111.118    |  4577.49    |
| GNBG-f14   | SOMA All-To-Best                   |  7530.96    | 3002.61     |  6925.83    |  3306.77     | 13241.1     |
| GNBG-f14   | SOMA All-To-Random                 |  8530.5     | 2475.8      |  7992.17    |  3589.22     | 17438.7     |
| GNBG-f14   | SOMA All-To-All                    |  8440.65    | 2215.09     |  8460.23    |  3171.74     | 14104.9     |
| GNBG-f14   | PSO V1: w=0.8->0.3, c=2.0, Star    |  4411.73    | 3319.63     |  3595.85    |   484.39     | 15853.7     |
| GNBG-f14   | PSO V2: w=0.7, c=1.49618, Star     | 14155.3     | 3910.46     | 14118.2     |  5260.09     | 21581.4     |
| GNBG-f14   | PSO V3: w=0.7, c=1.49618, Ring N=3 |  8478.73    | 3828.65     |  7746.57    |  3130.02     | 18238.8     |
 
![GNBG-f14 convergence](benchmark/results_gnbg/convergence_f14.png)
Nejlepšího výsledku dosáhl adaptivní DE jDE.
Za ním následují DE rand/1 a PSO V1.\
Nejslabších výsledků naopak dosáhly algoritmy GA Real (Gaussian), DE best/1 a PSO V2.\

## GNBG-f15
| Function   | Algorithm                          |        Mean |    Std.Dev. |      Median |        Min. |        Max. |
|:-----------|:-----------------------------------|------------:|------------:|------------:|------------:|------------:|
| GNBG-f15   | GA Real (Gaussian)                 |     6.3694  |    0.205182 |     6.36398 |     5.90111  |     6.79805 |
| GNBG-f15   | GA Real (Uniform)                  |     6.26231 |    0.220699 |     6.29679 |     5.71196  |     6.62347 |
| GNBG-f15   | DE rand/1                          |     5.83942 |    0.512103 |     5.91465 |     4.78258  |     6.75054 |
| GNBG-f15   | DE best/1                          |     7.05037 |    0.393431 |     7.07875 |     6.21051  |     7.89566 |
| GNBG-f15   | DE jDE                             |     5.97054 |    0.215756 |     5.99768 |     5.5821   |     6.52543 |
| GNBG-f15   | SOMA All-To-Best                   |     6.3545  |    0.113756 |     6.37188 |     6.11086  |     6.56269 |
| GNBG-f15   | SOMA All-To-Random                 |     6.14059 |    0.112902 |     6.13979 |     5.86799  |     6.34425 |
| GNBG-f15   | SOMA All-To-All                    |     6.20919 |    0.143055 |     6.22881 |     5.7231   |     6.44049 |
| GNBG-f15   | PSO V1: w=0.8->0.3, c=2.0, Star    |     6.23922 |    0.206057 |     6.21097 |     5.76511  |     6.59358 |
| GNBG-f15   | PSO V2: w=0.7, c=1.49618, Star     |     6.27528 |    0.204795 |     6.23154 |     5.88251  |     6.91612 |
| GNBG-f15   | PSO V3: w=0.7, c=1.49618, Ring N=3 |     6.12966 |    0.208627 |     6.11986 |     5.70071  |     6.59621 |

![GNBG-f15 convergence](benchmark/results_gnbg/convergence_f15.png)

Na f15 je patrné, že prudký počáteční pokles účelové funkce neznamená nejlepší konečný výsledek.\
U spousty algoritmů to bylo přesně naopak. Algoritmy, které konvergovaly zezačátku pomaleji dosáhly lepších výsledků.\
Nejlepších výsledků dosáhl DE rand/1, za ním DE jDE a SOMA All-To-Random společně s PSO V3.\
Nejslabších výsledků naopak dosáhl DE best/1, za ním GA Real (Gaussian) a SOMA All-To-Best.

## GNBG-f20
| Function   | Algorithm                          |        Mean |    Std.Dev. |      Median |        Min. |        Max. |
|:-----------|:-----------------------------------|------------:|------------:|------------:|------------:|------------:|
| GNBG-f20   | GA Real (Gaussian)                 |    12.3295  |    1.97789  |    12.9915  |     6.68932  |    15.291   |
| GNBG-f20   | GA Real (Uniform)                  |     8.57345 |    0.931677 |     8.6967  |     6.18469  |    10.6501  |
| GNBG-f20   | DE rand/1                          |     6.5543  |    1.57373  |     6.55341 |     2.90507  |     9.8421  |
| GNBG-f20   | DE best/1                          |    13.4729  |    1.05954  |    13.6296  |    11.6862   |    15.429   |
| GNBG-f20   | DE jDE                             |     3.21937 |    1.76196  |     2.54563 |     0.606828 |     6.48329 |
| GNBG-f20   | SOMA All-To-Best                   |     5.9535  |    1.50904  |     5.78085 |     3.12374  |    10.023   |
| GNBG-f20   | SOMA All-To-Random                 |     7.93559 |    1.10657  |     8.13979 |     5.73576  |    10.607   |
| GNBG-f20   | SOMA All-To-All                    |     9.19634 |    1.74725  |     9.33918 |     4.72142  |    13.5731  |
| GNBG-f20   | PSO V1: w=0.8->0.3, c=2.0, Star    |     6.40188 |    1.63765  |     6.77331 |     2.30582  |     8.50955 |
| GNBG-f20   | PSO V2: w=0.7, c=1.49618, Star     |    11.3106  |    1.48007  |    11.1494  |     8.36349  |    14.0387  |
| GNBG-f20   | PSO V3: w=0.7, c=1.49618, Ring N=3 |     8.64837 |    2.01159  |     8.55205 |     5.13222  |    13.27    |

![GNBG-f20 convergence](benchmark/results_gnbg/convergence_f20.png)

Na f20 je patrné, že i při zvýšeném počtu ohodnocení účelové funkce ve stovkách tisíců se některé algoritmy dále zlepšovaly.\
S velkým odstupem nejlepších výsledků dosáhl DE jDE, za ním SOMA All-To-Best a poté dvojice PSO V1 spolu s DE rand/1.\
Nejslabších výsledků dosáhl DE best/1, za ním GA Real (Gaussian) a PSO V2.