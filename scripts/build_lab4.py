"""Build the laboratory 4 notebook with short calls to source modules.

    .venv/bin/python scripts/build_lab4.py              # new, no outputs
    .venv/bin/python scripts/build_lab4.py --text-only  # outputs kept
    .venv/bin/python scripts/build_lab4.py --facts      # list the facts

Markdown quotes a number of the run as [[name]] or [[name:.3f]] (any format
spec); the names and values are those of ``eqgraph.facts.facts``, and an
unknown name is an error. A text-only update is allowed only when the code
cells are unchanged and the notebook was executed with the current results
and report code; it ends with the claims check.
"""

import argparse
from pathlib import Path

import nbformat

from eqgraph.facts import facts, render
from eqgraph.notebook import (
    KERNEL_DISPLAY_NAME,
    KERNEL_NAME,
    NOTEBOOK_PATH,
    notebook_stamp,
)

ROOT = Path(__file__).resolve().parents[1]
CELLS = (
    (
        "markdown",
        r"""# Лабораторная №4. Прогноз графа модели потоковой сетью

Продолжение [ЛР3](lab3_metropolis_hastings.ipynb). Там граф модели одной
выборки семплировался методом Метрополиса — Хастингса. Здесь сеть
обучается на коллекции пар «выборка — граф» и прогнозирует граф новой
выборки как последовательность графов.

| Пункт задания | Выбор |
|---|---|
| Коллекция выборок | [[models_synthetic]] синтетических уравнений по темам ЛР1 и [[models_lab]] моделей из проектов ЛР1; у каждой выборки копии с интервенцией |
| Критерий ЛР2 | Бутстреп, интервенция шумом и расстояние Вассерштейна $W_1$ — в неустойчивости рёбер |
| Целевая функция | $J(G)$ из ЛР3: точность, сложность, устойчивость к интервенции; отдельно считается совпадение с порождающим графом |
| Алгоритм | Дискретное согласование потоков (discrete flow matching) |""",
    ),
    (
        "code",
        """from pathlib import Path

from eqgraph import facts, notebook, plots, show

ROOT = Path.cwd()
ROOT = ROOT.parent if ROOT.name == "notebooks" else ROOT
saved = notebook.load_saved(ROOT)
show.environment()""",
    ),
    (
        "markdown",
        r"""## 1. Коллекция

Выборка — таблица измерений двух полей $a$ и $b$ во времени $t$ и,
возможно, в пространстве; $f(t)$ — известный вход. Модель выборки
задаётся графом $G$: это набор рёбер из $K=[[edges]]$ кандидатов
«слагаемое $\to$ производная по времени». Кандидаты:
$\dot a\leftarrow b,\ a,\ \partial a,\ \Delta a,\ a\,\partial a,\ \partial b$
и $\dot b\leftarrow a,\ b,\ \partial a,\ \Delta a,\ f,\ \dot f$.
Ребро $e$ несёт слагаемое $\varphi_e$ и параметр $w_e$; $|G|$ — число
рёбер. Уравнения модели:

$$
\dot a=\sum_{e\in G,\ e\to\dot a} w_e\,\varphi_e,\qquad
\dot b=\sum_{e\in G,\ e\to\dot b} w_e\,\varphi_e .
$$

В нескольких измерениях $\partial$ — оператор первого порядка (градиент,
дивергенция, ротор), $\Delta$ — лапласиан, $a\,\partial a$ — перенос.
Выборке доступны те кандидаты, которые вычислимы по её данным.

Параметры оцениваются регрессией в слабой форме: уравнение умножается
на гладкую функцию, равную нулю вне окна, и интегрируется по окну;
производные переносятся с измерений на эту функцию. Окна не
пересекаются; окно даёт строку регрессии на каждую компоненту поля,
$m$ — число строк.

В коллекции [[samples]] выборок. Базовая выборка ($\alpha=0$) — одна
реализация модели со своими начальными условиями или фрагмент готовых
данных (ниже). Стандартное отклонение
ошибки измерения поля $s$ — [[noise_fraction:.0%]] его пика:
в расчётные выборки такой шум добавлен, для измерений (турбина, тема 7)
это принятая величина. У базовой
выборки [[copies]] копии с интервенцией: к полям добавлен шум
$\alpha s\xi$, $\xi\sim N(0,1)$, $\alpha=[[copy_levels]]$. Порождающий
граф копии тот же. Базовая выборка и её копии лежат в одной части
разбиения.""",
    ),
    (
        "code",
        """show.models(saved)
show.parts(saved)""",
    ),
    (
        "markdown",
        r"""Из [[models_lab]] моделей ЛР1 у одной данные — измерение (турбина),
у двух — опубликованное моделирование (лабиринт, Эйлер), у остальных
получены по уравнениям и параметрам проектов. У турбины, лабиринта
и Эйлера базовые выборки — фрагменты готовых данных: блоки по времени
одного измерения, окна по времени траекторий и две половины области
одной траектории. Блок турбины и половина области Эйлера целиком лежат
в одной части разбиения: обучение и тест у них — разные фрагменты одних
данных. У турбины порождающий
граф — ожидаемое уравнение импульса. Данные темы 7 (растяжение
силикона) — измеренная статическая зависимость: такой модели
в библиотеке нет, порождающего графа у неё нет, она нужна в разделе 7.

На рисунке — все кандидаты и порождающие графы моделей ЛР1. Серые
линии — кандидаты, доступные выборке, но не входящие в граф.""",
    ),
    ("code", """plots.plot_library(ROOT, saved)"""),
    (
        "markdown",
        r"""## 2. Целевая функция и цели обучения

Целевая функция графа — из ЛР3:

$$
J(G)=\tfrac12\chi^2(G)+\tfrac12\ln m\,\Bigl(|G|+\lambda\sum_{e\in G}u_e\Bigr).
$$

$\chi^2(G)=\mathrm{RSS}(G)/\hat\sigma^2$: $\mathrm{RSS}(G)$ — сумма
квадратов остатков регрессии на рёбрах $G$, $\hat\sigma^2$ — остаточная
дисперсия графа со всеми доступными рёбрами. $u_e=\min(1,\rho_e)$ —
неустойчивость ребра к интервенции уровня $\alpha=[[alpha:g]]$, как
в ЛР3: $\rho_e$ — сдвиг бутстреп-распределения $w_e$ при интервенции,
делённый на его сдвиг при удалении ребра; сдвиги измерены расстоянием
Вассерштейна $W_1$. $\lambda=[[stability_weight:g]]$. При двух
производных $J$ — сумма по обеим регрессиям.

У выборки три графа:

- $G^{\circ}$ — порождающий: рёбра уравнения, по которому получена
  выборка (у турбины — ожидаемого уравнения; у выборки темы 7 его нет);
- $G^*=\arg\min_G J(G)$ — перебором всех графов на доступных рёбрах;
  целью обучения не назначается, с ним сравнивается прогноз;
- $\hat G$ — прогноз сети.

Цель обучения выбирается заново каждый раз, когда выборка попадает
в обучение: с вероятностью $\beta$ — её $G^{\circ}$, иначе равновероятно
один из [[draws]] графов, которые семплер ЛР3 (Метрополис — Хастингс
из $\pi(G)\propto\exp(-J(G))$) выдал для этой выборки.""",
    ),
    ("code", """show.objective(saved)"""),
    (
        "markdown",
        r"""Доля выборок, где $G^*$ равен $G^{\circ}$:
[[objective_synthetic_with_stability:.3f]] на синтетических
и [[objective_lab_with_stability:.3f]] на ЛР1; без слагаемого
устойчивости ($\lambda=0$) — [[objective_synthetic_without_stability:.3f]]
и [[objective_lab_without_stability:.3f]]. Реже всего $G^*$ равен
$G^{\circ}$ у турбины, лабиринта и теплопроводности. Ниже — та же доля
по уровням интервенции и самый частый $G^*$, отличный от $G^{\circ}$.""",
    ),
    ("code", """show.objective_levels(saved)"""),
    (
        "markdown",
        r"""У лабиринта и теплопроводности доля падает с ростом $\alpha$:
с [[objective_level_lab10_maze_0:.2f]]
до [[objective_level_lab10_maze_3:.2f]]
и с [[objective_level_lab09_heat_0:.2f]]
до [[objective_level_lab09_heat_3:.2f]]. У лабиринта $G^*$ чаще всего
получает лишнее ребро $\dot b\leftarrow a$, у теплопроводности теряет
ребро теплоотдачи $\dot a\leftarrow a$. У турбины доля от $\alpha$
не зависит; чаще всего её $G^*$ — один перенос
$\dot a\leftarrow a\,\partial a$, без вязкого слагаемого.

## 3. Алгоритм

Граф записан вектором $z\in\{0,1\}^K$: $z^k=1$, если ребро $k$ есть;
$A$ — множество доступных рёбер выборки. Сеть учится переводить исходный
граф $z_0$ в целевой $z_1$ за время потока $\tau\in[0,1]$ (буква $t$
занята временем выборки).

**Путь.** Промежуточный граф $z_\tau$ берёт каждое ребро из $z_1$
с вероятностью $\tau$, иначе из $z_0$, независимо по рёбрам.

**Сеть.** $p_\theta^k(z_\tau,\tau,c)$ — вероятность того, что ребро $k$
есть в целевом графе; $\theta$ — веса сети, $c$ — описание выборки.
Вход сети: $z_\tau$, маска доступных рёбер, $\tau$ и $c$. Функция
потерь — перекрёстная энтропия по доступным рёбрам:

$$
L(\theta)=-\,\mathbb E\sum_{k\in A}\Bigl(z_1^k\ln p_\theta^k
+(1-z_1^k)\ln\bigl(1-p_\theta^k\bigr)\Bigr),
$$

среднее — по выборкам, целям $z_1$, исходным графам $z_0$,
$\tau\sim U[0,1]$ и пути.

**Прогноз.** $N$ шагов Эйлера, $\tau_n=n/N$. На шаге $n=0,\dots,N-1$
каждое доступное ребро с вероятностью $1/(N-n)$ получает новое значение:
1 с вероятностью $p_\theta^k(z_{\tau_n},\tau_n,c)$, иначе 0. Остальные
рёбра не меняются. $1/(N-n)$ — вероятность того, что ребро, ещё не
взятое из цели, берётся из неё на этом шаге пути. Одна цепь даёт
последовательность графов $G_0,\dots,G_N$. Прогноз $\hat G$ — самый
частый конечный граф среди $D$ цепей.

**Описание выборки** $c$ — [[network_condition_size]] чисел. Для каждой
из двух регрессий: косинусы углов между всеми парами её столбцов
и между столбцами и левой частью $y$; $\log_{10}(\|y\|^2/\hat\sigma^2)$;
$\ln m$. Кроме того, неустойчивости $u_e$ в графе со всеми доступными
рёбрами. Для недоступных кандидатов стоят нули. По косинусам
и $\|y\|^2/\hat\sigma^2$ значение $\chi^2$ любого графа
восстанавливается точно.

**Что изменено.** Основа — дискретное согласование потоков
(Gat и др., 2024; Campbell и др., 2024).

| | В статьях | В работе | Зачем |
|---|---|---|---|
| Состояние | последовательность токенов | вектор рёбер $z$ | состояние — граф модели |
| Исходное состояние | маска или равномерный шум | пустой, полный или случайный граф (доступное ребро с вероятностью $1/2$) | промежуточные состояния — графы без маски: каждый можно подогнать к данным |
| Условие | нет или текстовая подсказка | описание выборки $c$ | одна сеть на всю коллекцию |
| Цели | данные | $G^{\circ}$ и графы семплера ЛР3 | совпадение со структурой и малое $J$ |
| Ответ | один семпл | самый частый из $D$ конечных графов; пустой граф по правилу отказа (раздел 7) | одна модель на выборку |

Нормализующие потоки определены для непрерывных переменных, а граф
дискретен, поэтому взят дискретный вариант.""",
    ),
    ("code", """show.network(saved)"""),
    (
        "markdown",
        r"""## 4. Корректность

Если сеть возвращает точную вероятность ребра в цели при данном
$z_\tau$, то при $N\to\infty$ распределение конечного графа цепи равно
распределению целей (Gat и др., 2024; Campbell и др., 2024).

Проверка на задаче с известным ответом: три ребра, цели — пустой
и полный граф с вероятностями $1/2$, то есть рёбра полностью зависимы.
Вероятность ребра в цели вычислена по формуле Байеса. Распределение
конечного графа получено точно, произведением матриц перехода
$8\times8$, без семплирования. Мера расхождения — полная вариация:
половина суммы модулей разностей вероятностей по всем графам.""",
    ),
    (
        "code",
        """check = notebook.exact_check()
show.correctness(check)
plots.plot_correctness(ROOT, saved, check)""",
    ),
    (
        "markdown",
        r"""Полная вариация до распределения целей убывает как $1/N$ при полном
и пустом исходном графе и как $1/N^2$ при случайном: при росте $N$
с 256 до 1024 она падает с [[exact_empty_256:.4f]]
до [[exact_empty_1024:.5f]] и с [[exact_random_256:.1e]]
до [[exact_random_1024:.1e]]. При $N=[[network_steps]]$ и пустом
исходном графе она равна [[exact_empty_32:.3f]]. Контроль выдаёт верные
частоты рёбер, но не смотрит на текущий граф: зависимость рёбер
теряется, расстояние остаётся [[exact_control_32:.2f]].

## 5. Обучение и прогноз

Сетка: три исходных графа, $\beta\in\{0,\ 0.5,\ 1\}$, три запуска
с разным начальным состоянием генератора случайных чисел —
[[network_networks_grid]] сетей. Обучение останавливается, когда
функция потерь на валидационной части перестаёт уменьшаться.
$\beta=[[main_beta:g]]$ задано до эксперимента, исходный граф выбран
по валидации. $N=[[network_steps]]$, $D=[[network_forecast_draws]]$.

В таблице — доли выборок: прогноз равен $G^{\circ}$; равен $G^*$;
базовая выборка и все её копии получили один граф. Тестовые столбцы —
средние по запускам; для валидации в скобках минимум и максимум.""",
    ),
    ("code", """show.configurations(saved)"""),
    (
        "markdown",
        r"""С ростом $\beta$ прогноз чаще равен $G^{\circ}$ и чаще один на всех
уровнях интервенции, а на синтетике реже равен $G^*$. На валидации
различия между исходными графами при $\beta=[[main_beta:g]]$ лежат
в пределах разброса по запускам. Основная конфигурация — исходный граф
[[main_source]], $\beta=[[main_beta:g]]$. Основная сеть — тот её запуск,
у которого прогноз чаще всего равен $G^{\circ}$ на валидации.

Ниже она сравнивается с минимумом $J$, с минимумом $J$ без слагаемого
устойчивости, с постоянным графом — самым частым порождающим графом
обучающей части — и с сетью, в описание выборки которой добавлен
прирост $\chi^2$ при удалении каждого ребра. Расстояние Жаккара между
графами — единица минус доля общих рёбер среди рёбер их объединения.""",
    ),
    (
        "code",
        """show.baselines(saved)
plots.plot_models(ROOT, facts.per_model(saved))""",
    ),
    (
        "markdown",
        r"""Доля тестовых выборок, где прогноз равен порождающему графу:
[[test_synthetic_network_exact_truth:.3f]] на синтетических
и [[test_lab_network_exact_truth:.3f]] на ЛР1 (среднее по трём
запускам); у минимума $J$ — [[test_synthetic_minimiser_exact_truth:.3f]]
и [[test_lab_minimiser_exact_truth:.3f]]. Сеть обучалась на порождающих
графах тех же моделей, тест — другие их выборки; минимум $J$
порождающих графов не использует.

Доля базовых выборок ЛР1 с одним графом на всех уровнях интервенции:
[[test_lab_network_same_graph_all_levels:.3f]] у сети,
[[test_lab_minimiser_same_graph_all_levels:.3f]] у минимума $J$.

Прирост $\chi^2$ в описании выборки повышает точность на синтетике
до [[gains_synthetic_exact_truth:.3f]]; на ЛР1 результат остаётся
в пределах разброса по запускам ([[gains_lab_exact_truth:.3f]]).

По моделям (рисунок) сеть выигрывает там, где $G^*$ часто не равен
$G^{\circ}$: на турбине ([[model_lab02_turbine_network:.2f]] против
[[model_lab02_turbine_minimiser:.2f]]), теплопроводности и лабиринте.
Сеть проигрывает на синтетическом уравнении аэродинамики темы 2
и на модели Эйлера: [[model_lab11_euler_network:.2f]] в среднем
по запускам
(от [[model_lab11_euler_network_min:.2f]]
до [[model_lab11_euler_network_max:.2f]]) против
[[model_lab11_euler_minimiser:.2f]]. Основная сеть
в [[euler_forecast_share:.0%]] тестовых выборок Эйлера выдаёт граф
[[euler_forecast]] — порождающий граф с лишним вязким слагаемым.

**Распределение графов.** При $\beta=0$ сеть учится только на графах
семплера. В таблице — сети с $\beta=0$ и исходным графом основной
конфигурации, три запуска: полная вариация между частотами конечных
графов сети и частотами графов семплера, средняя по тестовым выборкам.
Уровень шума — полная вариация между двумя независимыми наборами тех же
размеров из $\pi(G)$.""",
    ),
    ("code", """show.posterior(saved)"""),
    (
        "markdown",
        r"""Расхождение в несколько раз выше уровня шума: распределение семплера
сеть воспроизводит грубо.

**Последовательность графов.** Пример — первая тестовая выборка
RLC-контура темы 6: заряд $a$ и ток $b$ после включения напряжения
$f=1$. Прогноз вычисляется заново по сохранённым весам сети.""",
    ),
    (
        "code",
        """first, second = facts.example_items(saved)
made = notebook.live_forecast(ROOT, saved, first["row"])
plots.plot_sequence(ROOT, saved, first)
show.live_forecast(saved, first, made)""",
    ),
    (
        "markdown",
        r"""Цепь начинается с пустого графа, добавляет по одному ребру
[[rlc_changes]] раза и приходит в порождающий граф; в нём заканчиваются
[[rlc_share:.0%]] цепей.

Нижняя панель — параметры вдоль цепи. На шаге $n$ параметры рёбер графа
$G_n$ минимизируют

$$
\mathrm{RSS}_{G_n}(w)/\hat\sigma^2+\gamma\,\|w-w_{n-1}\|^2 ,
$$

где $w_{n-1}$ — параметры предыдущего шага, для нового ребра — ноль.
Штраф удерживает параметр сохранившегося ребра у прежнего значения.
$\gamma=[[inherit_strength:g]]$ — наибольшая сила штрафа из сетки, при
которой параметры конечного графа у всех тестовых цепей отходят
от наименьших квадратов меньше чем на [[inherit_limit:.0%]]. При ней
наследование почти не видно: когда появляется $\dot b\leftarrow f$,
параметр $\dot b\leftarrow a$ меняется скачком. Большее $\gamma$
сохраняет значения, но смещает параметры конечного графа.

## 6. Выборка и её аппроксимация

Параметры на рёбрах прогноза оценены наименьшими квадратами в слабой
форме, без штрафа.""",
    ),
    (
        "code",
        """show.weights(first)
plots.plot_approximation(ROOT, first)""",
    ),
    (
        "markdown",
        r"""Параметры отличаются от параметров уравнения проекта не больше чем
на [[rlc_w_max_difference:.3f]]. Аппроксимация данных — решение
уравнений модели от первого измеренного состояния. Относительная
ошибка — норма разности решения и измерений, делённая на норму
измерений: [[rlc_error_a:.1%]] для $a$ и [[rlc_error_b:.1%]] для $b$.
Среднеквадратичная разность равна [[rlc_noise_ratio_a:.2f]]
и [[rlc_noise_ratio_b:.2f]] стандартного отклонения ошибки измерения
соответствующего поля.

Вторая выборка — измерение: скорость в следе модели турбины, первая
тестовая выборка.""",
    ),
    (
        "code",
        """plots.plot_sequence(ROOT, saved, second)
show.weights(second)
plots.plot_approximation(ROOT, second)""",
    ),
    (
        "markdown",
        r"""Прогноз равен ожидаемому уравнению импульса: перенос и вязкость.
В этом графе заканчиваются [[turbine_share:.0%]] цепей. $R^2$ регрессии
для $\dot a$ равен [[turbine_r2_a:.2f]]. Параметр переноса
[[turbine_w_fit_a_ada:.2f]] при ожидаемом $-1$. Параметр вязкости
[[turbine_w_fit_a_lapa:.3f]] при ожидаемом
[[turbine_w_true_a_lapa:.4f]]: знак другой. Решения уравнения в частных
производных в работе нет, поэтому для выборок с пространственными
координатами показано только качество слабой формы.

## 7. Вне коллекции

**Правило отказа.** Возвращается пустой граф $\varnothing$ — простейшая
модель, — если выборка далека от обучающих или прогноз не лучше
$\varnothing$ по $J$. Выборка далека, если евклидово расстояние от её
описания $c$ до ближайшей обучающей выборки больше
[[novelty_quantile:g]]-квантили таких расстояний на валидации; описания
приведены к единичному разбросу по обучающим выборкам. Доли совпадений
ниже посчитаны по прогнозу $\hat G$ до применения правила.

**Без одной модели ЛР1.** Сеть основной конфигурации обучена без всех
выборок одной модели ЛР1 и прогнозирует эти выборки; три запуска
на каждую из [[models_lab]] моделей.""",
    ),
    (
        "code",
        """show.held_out_models(saved)
plots.plot_held_out(ROOT, facts.held_out_labs(saved))""",
    ),
    (
        "markdown",
        r"""Результат зависит от модели: RLC-контур —
[[held_lab_lab06_rlc_network:.2f]], Максвелл —
[[held_lab_lab04_maxwell_network:.2f]], теплопроводность —
[[held_lab_lab09_heat_network:.2f]]. Порождающий граф Максвелла есть
у двух синтетических уравнений обучения, но доля его выборок, далёких
от обучающих, — [[held_lab_lab04_maxwell_novel:.2f]].

**Без одного порождающего графа.** Из обучения убраны все выборки
с одним порождающим графом, синтетические и ЛР1. Среди графов семплера
у оставшихся выборок этот граф может встречаться.""",
    ),
    ("code", """show.held_out_graphs(saved)"""),
    (
        "markdown",
        r"""Исключённый порождающий граф сеть обычно не находит. Хотя бы
в половине выборок она находит его только в трёх строках таблицы:
Навье — Стокс ЛР1 ([[held_structure_eq01_lab_network:.2f]];
на синтетических выборках с тем же графом
[[held_structure_eq01_synthetic_network:.2f]]), мембрана
([[held_structure_lab09_membrane_lab_network:.2f]]) и турбина
([[held_structure_lab02_turbine_lab_network:.2f]]; у минимума $J$
на ней [[held_structure_lab02_turbine_lab_minimiser:.2f]]). В остальных
строках доля у сети в среднем по запускам не выше
[[held_structure_rest_network_max:.2f]],
а у минимума $J$, который от обучения не зависит, не ниже
[[held_structure_rest_minimiser_min:.2f]]. Сеть распознаёт модель среди
виденных; новую структуру она обычно не выводит. Разных порождающих
графов в коллекции [[structures]].

**Выборка вне библиотеки.** Растяжение силикона (тема 7): напряжение
как функция удлинения, уравнения для производной по времени у неё нет.
Кратность растяжения взята как $a$, напряжение как $b$, обе в долях
своего пика; время — время испытания. Строки регрессии строятся так же,
как для остальных выборок.""",
    ),
    ("code", """show.outside(saved)"""),
    (
        "markdown",
        r"""На всех уровнях интервенции сеть прогнозирует пустой граф, а $G^*$
меняется от уровня к уровню. Расстояния до обучающих выборок —
[[outside_0_distance:.1f]], [[outside_1_distance:.1f]],
[[outside_2_distance:.1f]] и [[outside_3_distance:.1f]] при пороге
[[outside_0_threshold:.1f]]: правило отказа срабатывает.

Ниже — как часто срабатывает правило и как расстояние отделяет неверные
прогнозы от верных.""",
    ),
    ("code", """show.fallback(saved)"""),
    (
        "markdown",
        r"""На тесте правило срабатывает на
[[fallback_test_synthetic_fired:.1%]] синтетических выборок и ни на
одной выборке ЛР1. У сетей без одной модели ЛР1 расстояние плохо
отделяет неверные прогнозы от верных: далёкими признаны
[[separation_lab_novel_if_wrong:.0%]] неверных прогнозов
и [[separation_lab_novel_if_right:.0%]] верных, площадь под ROC-кривой
[[separation_lab_auc:.2f]] (0.5 — случайный уровень). У сетей без одного
графа —
[[separation_structure_novel_if_wrong:.0%]]
и [[separation_structure_novel_if_right:.0%]], площадь
[[separation_structure_auc:.2f]].

## 8. Затраты

Семплер ЛР3 и прогноз сети на [[cost_samples]] тестовых выборках,
один поток.""",
    ),
    ("code", """show.cost(saved)"""),
    (
        "markdown",
        r"""Медиана числа графов, для которых семплер вычисляет $J$, —
[[cost_distinct_graphs_median:.0f]]; прогнозу $J$ нужна только в правиле
отказа, для своего графа и пустого.
Прогноз вместе с описанием выборки быстрее
в [[cost_sampler_over_forecast_median:.0f]] раз; с построением строк
регрессии, общим для обоих, — в [[cost_with_preparation_median:.0f]]
раз. Обучение сюда не входит: задание основной сети — обучение
и прогноз для всех выборок — занимает [[network_main_seconds:.0f]] с.

## Источники

- Gat I. и др. (2024). Discrete Flow Matching. <https://arxiv.org/abs/2407.15595>
- Campbell A. и др. (2024). Generative Flows on Discrete State-Spaces. <https://arxiv.org/abs/2402.04997>
- Lipman Y. и др. (2023). Flow Matching for Generative Modeling. <https://arxiv.org/abs/2210.02747>
- Lorch L. и др. (2022). Amortized Inference for Causal Structure Learning. <https://arxiv.org/abs/2205.12934>
- Messenger D. A., Bortz D. M. (2021). Weak SINDy for partial differential equations. <https://doi.org/10.1016/j.jcp.2021.110525>
- Reinbold P. A. K., Gurevich D. R., Grigoriev R. O. (2020). Using noisy or incomplete data to discover models of spatiotemporal dynamics. <https://arxiv.org/abs/1911.03365>
- Данные и остальные источники: [`docs/LAB4_GUIDE.md`](../docs/LAB4_GUIDE.md).""",
    ),
)


def sources(values):
    """Cell types and sources of the notebook, the text rendered with the
    facts ``values``."""
    return [
        (kind, render(source, values) if kind == "markdown" else source)
        for kind, source in CELLS
    ]


def build(path, values):
    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": KERNEL_DISPLAY_NAME,
        "language": "python",
        "name": KERNEL_NAME,
    }
    notebook.metadata["language_info"] = {"name": "python"}
    notebook.metadata["eqgraph"] = notebook_stamp()
    notebook.cells = [
        nbformat.v4.new_markdown_cell(source)
        if kind == "markdown"
        else nbformat.v4.new_code_cell(source)
        for kind, source in sources(values)
    ]
    nbformat.write(notebook, path)


def update_text(path, values):
    """Replace the markdown of an executed notebook without rerunning it."""
    from check_lab4_claims import check_claims

    notebook = nbformat.read(path, as_version=4)
    expected = sources(values)
    stored = [(cell.cell_type, cell.source) for cell in notebook.cells]
    if [kind for kind, _ in stored] != [kind for kind, _ in expected] or any(
        old != new for old, new in zip(stored, expected) if new[0] == "code"
    ):
        raise SystemExit(
            "Code cells changed: rebuild and execute the notebook instead"
        )
    if notebook.metadata.get("eqgraph") != notebook_stamp():
        raise SystemExit(
            "The results or the report code changed after the notebook was "
            "executed: rebuild and execute it instead"
        )
    for cell, (_, source) in zip(notebook.cells, expected):
        cell.source = source
    nbformat.write(notebook, path)
    check_claims(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text-only", action="store_true")
    group.add_argument("--facts", action="store_true")
    arguments = parser.parse_args()
    values = facts(ROOT)
    path = ROOT / NOTEBOOK_PATH
    if arguments.facts:
        for name, value in values.items():
            print(f"{name} = {value!r}")
    elif arguments.text_only:
        update_text(path, values)
        print(f"Updated the text of {path}; it agrees with the results")
    else:
        build(path, values)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
