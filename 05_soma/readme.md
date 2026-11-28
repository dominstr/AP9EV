# SOMA

## All-To-Best
Tato varianta si dle očekávání vedla velmi dobře. Je to dáno tím, že se jedinci pohybují směrem k nejlepšímu jedinci, což je relativně snadné pro funkci Ackley, která má jedno globální minimum uprostřed.
U složitější funkce Rastrigin však dosáhla horších výsledků než ostatní varianty, protože snadněji uvázne v lokálním minimu.

## All-To-Random
Díky náhodnému výběru leadera lépe prozkoumává prostor a je méně náchylná k uváznutí v lokálním minimu.
To se vyborně hodí pro funkci Rastrigin, kde dosáhla nejlepšího výsledku nebo Schwefel, kde se blíží výsledkům All-To-Best, i když o pár iterací později.
U funkce Ackley dosáhla trochu horších výsledku než All-To-Best.

## All-To-All
Ze všech variant má nejpomalejší konvergenci, což je dáno výpočetní náročností vzhledem k velikosti populace, kdy každý jedinec putuje ke všem ostatním.
Pro funkci Rastrigin dosahuje po delším čase podobných výsledků jako All-To-Best. Pro funkce Ackley a Schwefel dosahuje nejhorších výsledků ze všech testovaných variant.

![result.png](result.png)