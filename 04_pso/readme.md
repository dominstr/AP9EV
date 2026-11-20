# Particle swarm optimization

### Společné parametry
* **Velikost populace: 40**
* **Počet dimenzí: 10**
* **Ukončovací podmínka: 20 000 ohodnocení účelové funkce**
* **Počet nezávislých běhů: 30**
* **Počáteční rychlost: v(0) = 0** 

| Varianta | Setrvačnost (w)              | Učící koeficienty (c1, c2) | Topologie                                              |
| :--- |:-----------------------------| :--- |:-------------------------------------------------------|
| **V1** | Lineárně klesající 0,8 → 0,3 | c1 = 2,0, c2 = 2,0 | Hvězda                                                 |
| **V2** | Konstantní w = 0,7           | c1 = 1,49618, c2 = 1,49618 | Hvězda                                                 |
| **V3** | Konstantní w = 0,7           | c1 = 1,49618, c2 = 1,49618 | Kruhová - velikost sousedství N=3)                     |

## V1 - lineárně klesající setrvačnost, hvězda
Díky vyšší setrvačnosti na začátku se částice více rozletí po prostoru a prozkoumávají větší oblast.
Proto se k cíli zpočátku přibližuje pomaleji, než ostatní varianty, zejména u funkcí Sphere a Rosenbrock.
Jakmile setrvačnost klesne, hejno zpomalí a dolaďuje řešení. Díky tomu je nejlepší ze všech variant pro funkci Rastrigin.

## V2 - konstantní setrvačnost, hvězda
Tato varianta je nejrychlejší na u funkcí s hladkým průběhem, jako je Sphere nebo Rosenbrock.
Protože všeichni jedinci okamžitě vidí nejlepší řešení celého hejna, rychle se k němu snaží přiblížit.
Naopak u funkcí s mnoha lokálními extrémy, jako je Rastrigin, se může stát, že se hejno slétne do lokálním minima a předčasně konverguje.

## V3 - konstantní setrvačnost, kruh
Oproti hvězdě si tu jedinci předávají informace jen se svými nejbližšími sousedy v kruhu (3 vlevo a 3 vpravo).
Zpráva o nejlepším nalezeném místě se tak hejnem šíří pomaleji.
Na jednoduché funkci Sphere je kvůli tomu konvergence pomalejší než u V2, ale na funkci Rastrigin to může být výhoda,
protože hejno zůstává déle rozptýlené, neskončí tak snadno v lokálním minimu a dosáhne lepšího výsledku než V2.

![convergence.png](convergence.png)