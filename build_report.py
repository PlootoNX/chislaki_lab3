from pathlib import Path
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
pdfmetrics.registerFont(TTFont("Arial", "/System/Library/Fonts/Supplemental/Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))
styles = getSampleStyleSheet()
for style in styles.byName.values():
    style.fontName = "Arial"
styles["Title"].fontName = "Arial-Bold"
styles["Title"].fontSize = 22
styles["Title"].leading = 27
styles["Heading1"].fontName = "Arial-Bold"
styles["Heading1"].fontSize = 16
styles["Heading1"].spaceBefore = 10
styles["Heading1"].spaceAfter = 8
styles["Heading2"].fontName = "Arial-Bold"
styles["Heading2"].fontSize = 12
styles["Heading2"].spaceBefore = 8
styles["Heading2"].spaceAfter = 5
styles["BodyText"].fontSize = 10
styles["BodyText"].leading = 14
styles["BodyText"].alignment = TA_JUSTIFY
styles["BodyText"].spaceAfter = 6
caption = ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=8.5, leading=11, alignment=TA_CENTER)
small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8.5, leading=11)
styles.add(ParagraphStyle("Center", parent=styles["BodyText"], alignment=TA_CENTER))

synthetic = pd.read_csv(ROOT / "tables/synthetic_summary.csv", index_col=0)
iris_summary = pd.read_csv(ROOT / "tables/iris_summary.csv", index_col=0)
by_species = pd.read_csv(ROOT / "tables/petal_length_by_species.csv", index_col=0)
correlations = pd.read_csv(ROOT / "tables/correlations.csv", index_col=0)
metrics = json.loads((ROOT / "tables/metrics.json").read_text(encoding="utf-8"))
iris = pd.read_csv(ROOT / "data/iris.csv")
story = []


def p(text, style="BodyText"):
    story.append(Paragraph(text, styles[style]))


def table(df, digits=4, index_name=""):
    headers = [index_name] + list(df.columns)
    data = [[Paragraph(str(h), small) for h in headers]]
    for index, row in df.iterrows():
        data.append([Paragraph(str(index), small)] + [f"{value:.{digits}f}" if isinstance(value, float) else str(value) for value in row])
    widths = [3.0 * cm] + [(17.2 * cm - 3.0 * cm) / len(df.columns)] * len(df.columns)
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Arial"), ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
        ("FONTNAME", (0, 0), (-1, 0), "Arial-Bold"), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.25 * cm))


def figure(number, height=9.0):
    story.append(Image(str(ROOT / f"figures/{number}.png"), width=17.0 * cm, height=height * cm, kind="proportional"))
    story.append(Spacer(1, 0.15 * cm))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(A4[0] / 2, 0.8 * cm, f"Страница {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, rightMargin=1.5 * cm, leftMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Лабораторная работа 3 — Основы статистики и визуализации данных", author="")
story.append(Spacer(1, 3.0 * cm))
p("ЛАБОРАТОРНАЯ РАБОТА № 3", "Title")
p("Основы статистики и визуализации данных", "Title")
story.append(Spacer(1, 1.0 * cm))
p("Числовые характеристики, Matplotlib и Plotly", "Heading2")
story.append(Spacer(1, 4.0 * cm))
p("Репозиторий: <link href='https://github.com/PlootoNX/chislaki_lab3' color='blue'>github.com/PlootoNX/chislaki_lab3</link>", "Center")
story.append(Spacer(1, 0.5 * cm))
p("Выполнил: Осетров Ярослав", "Center")
p("ИСУ: 558078", "Center")
story.append(Spacer(1, 5.0 * cm))
p("2026", "Center")
story.append(PageBreak())

p("1. Подготовка данных", "Heading1")
p("Синтетические данные сформированы генератором <b>numpy.random.default_rng(67)</b>. A содержит 1000 значений нормального распределения N(0, 1), B — 1000 значений равномерного распределения на [−3; 3]. C получена объединением 500 значений N(−2; 0,5²) и 500 значений N(2; 0,5²) с последующим перемешиванием. Выборки сохранены в <i>data/synthetic_samples.csv</i>.")
p("Набор Iris загружен через <i>sklearn.datasets.load_iris(as_frame=True)</i>. Строка соответствует одному растению. Столбцы sepal_length и sepal_width — длина и ширина чашелистика, petal_length и petal_width — длина и ширина лепестка; все измерения указаны в сантиметрах. Столбец species содержит название вида.")
p("<b>Первые пять строк:</b>")
first = iris.head().copy()
first.index = range(1, 6)
table(first, digits=1, index_name="№")
p("Размер таблицы: <b>150 × 5</b>. Типы четырёх измерений — float64, species — object (категориальный текстовый признак). Пропусков во всей таблице: <b>0</b>. Каждый вид — setosa, versicolor и virginica — представлен <b>50 наблюдениями</b>.")

p("2. Базовые характеристики", "Heading1")
p("Стандартное отклонение вычислено как выборочное, с n−1 в знаменателе. Размах R = x<sub>max</sub> − x<sub>min</sub>, интерквартильный размах IQR = Q<sub>0,75</sub> − Q<sub>0,25</sub>.")
p("Сводная таблица синтетических выборок:", "Heading2")
table(synthetic)
p("Сводная таблица числовых признаков Iris (измерения в см):", "Heading2")
table(iris_summary)
p("Длина лепестка по видам:", "Heading2")
table(by_species)
p("Первые пять элементов отсортированной A: " + ", ".join(f"{x:.4f}" for x in metrics["A_sorted_first"]) + ". Последние пять: " + ", ".join(f"{x:.4f}" for x in metrics["A_sorted_last"]) + ".")
p(f"Наибольшее стандартное отклонение среди A, B и C имеет <b>C: {synthetic.loc['C', 'std']:.4f}</b>. Наибольший IQR среди признаков Iris имеет <b>petal_length: {iris_summary.loc['petal_length', 'IQR']:.1f} см</b>.")

p("3. Графики в Matplotlib и Plotly", "Heading1")
p("Для каждого основного построения созданы обе версии. PNG-файлы получены в Matplotlib, автономные HTML-файлы — в Plotly с встроенной библиотекой, поэтому они открываются без интернета.")
p("3.1. Гистограммы синтетических данных", "Heading2")
figure("01_synthetic_histograms", 6.0)
p("Все гистограммы используют 20 одинаковых по ширине интервалов на общем диапазоне. A имеет один центр около нуля, B распределена сравнительно равномерно, C демонстрирует два скопления около −2 и 2. Красная линия — среднее, зелёная — медиана.")
p("3.2. Число интервалов для C", "Heading2")
figure("02_bin_comparison", 6.0)
p("При 5 интервалах детали сглаживаются, но разделение на две группы остаётся. При 15 скопления различимы наиболее отчётливо. При 40 растёт случайная неровность столбцов, однако бимодальность и общий диапазон сохраняются.")
story.append(PageBreak())
p("3.3. Число растений каждого вида", "Heading2")
figure("03_species_counts", 8.0)
p("Виды сбалансированы: по 50 растений, то есть по 33,3%. Столбчатая диаграмма сравнивает частоты отдельных категорий; её столбцы не обязаны соприкасаться. Гистограмма показывает частоты числового признака в упорядоченных интервалах, а ширина интервалов влияет на форму изображения.")
p("3.4. Ящики с усами", "Heading2")
figure("04_petal_boxplot", 8.0)
p("Центральные линии соответствуют медианам 1,50; 4,35 и 5,55 см. Высоты ящиков равны IQR внутри каждого вида. Усы продолжены до самых удалённых наблюдений в пределах 1,5 IQR от соответствующего квартиля; точки дальше считаются выбросами.")
story.append(PageBreak())
p("3.5–3.7. Диаграмма рассеяния и корреляции", "Heading2")
figure("05_petal_scatter", 9.0)
p("Setosa почти полностью отделена от остальных видов по размерам лепестка. Versicolor и virginica частично перекрываются в области длины примерно 4,5–5,1 см и ширины 1,4–1,8 см. В целом с ростом длины лепестка возрастает его ширина.")
figure("06_correlations", 9.0)
story.append(PageBreak())
p("Корреляции Пирсона рассчитаны только между четырьмя измерениями:", "BodyText")
table(correlations)
p(f"Наибольший модуль корреляции среди разных признаков — у пары <b>petal_length и petal_width: r = {metrics['max_correlation']:.4f}</b>. Диаграмма рассеяния показывает сильную положительную, близкую к линейной связь в объединённой выборке. Это статистическая связь, а не доказательство причинного влияния.")
p("3.8. Эмпирические функции распределения", "Heading2")
p("Для упорядоченных значений использована ступенчатая функция F̂<sub>n</sub>(x) = (1/n) Σ 1(X<sub>k</sub> ≤ x). Пунктирная горизонталь соответствует накопленной доле 0,5; вертикальные пунктиры отмечают медианы.")
figure("07_ecdf", 8.5)
p("Доли растений с petal_length ≤ 4 см: <b>setosa — 1,00 (50/50), versicolor — 0,32 (16/50), virginica — 0,00 (0/50)</b>. Эти значения совпадают со значениями ступенчатых кривых при x = 4.")
p("B растёт почти линейно, что согласуется с равномерным распределением; A круче всего поднимается около нуля. C имеет два участка быстрого роста около −2 и 2 и почти плоский участок между ними. Setosa содержит наименьшие длины лепестков и самую плотную группу; versicolor и virginica сдвинуты к большим значениям и имеют больший разброс.")
story.append(PageBreak())

p("4. Наблюдения и гипотезы", "Heading1")
p(f"<b>Наблюдение 1.</b> A одномодальна и почти симметрична: среднее {synthetic.loc['A', 'mean']:.4f}, медиана {synthetic.loc['A', 'median']:.4f}, стандартное отклонение {synthetic.loc['A', 'std']:.4f}. Это подтверждается первой гистограммой и одним крутым участком ЭФР около нуля.".replace("-", "−"))
p(f"<b>Наблюдение 2.</b> C бимодальна: два скопления около −2 и 2 видны на гистограммах. Из-за разнесённых групп её стандартное отклонение {synthetic.loc['C', 'std']:.4f} наибольшее среди синтетических выборок, а IQR равен {synthetic.loc['C', 'IQR']:.4f}. Среднее {synthetic.loc['C', 'mean']:.4f} само по себе не описывает ни одно из скоплений.".replace("-", "−"))
p("<b>Наблюдение 3.</b> В Iris setosa заметно отделена от остальных по размерам лепестка: её средняя длина 1,462 см против 4,260 и 5,552 см у versicolor и virginica. Последние два вида частично перекрываются на диаграмме рассеяния. В объединённых данных длина и ширина лепестка сильно положительно связаны (r = 0,9629).")
p("<b>Гипотеза 1.</b> Для разделения setosa и двух остальных видов длина лепестка информативнее ширины чашелистика. Основание — почти отсутствующее перекрытие setosa по petal_length и значительный IQR этого признака (3,5 см) в объединённой выборке. Для дальнейшей проверки следует построить ящики с усами и ЭФР sepal_width по видам, рассчитать различия медиан и доли попарно перекрывающихся наблюдений.")
p("<b>Гипотеза 2.</b> Связь длины и ширины лепестка внутри каждого вида может быть слабее, чем в объединённых данных. Основание — общий тренд на диаграмме частично возникает из-за сдвига центров трёх групп. Следует рассчитать отдельные коэффициенты корреляции и построить три диаграммы с линиями тренда; для проверки переносимости вывода полезны новые независимые наблюдения.")

p("5. Устойчивость среднего и медианы", "Heading1")
p("Выбран вид <b>virginica</b>, n = 50. Исходные среднее и медиана petal_length равны <b>5,552 и 5,550 см</b>. Сгенерировано 1000 бутстреп-выборок объёма 50 с возвращением; использован отдельный генератор с начальным состоянием 67. Для каждой выборки вычислены обе характеристики.")
figure("08_bootstrap", 7.5)
p(f"Стандартное отклонение бутстреп-средних — <b>{metrics['bootstrap_mean_std']:.4f} см</b>, диапазон — {metrics['bootstrap_mean_range'][0]:.2f}–{metrics['bootstrap_mean_range'][1]:.2f} см. Для бутстреп-медиан стандартное отклонение — <b>{metrics['bootstrap_median_std']:.4f} см</b>, диапазон — {metrics['bootstrap_median_range'][0]:.2f}–{metrics['bootstrap_median_range'][1]:.2f} см.")
p("В данном эксперименте медиана изменяется сильнее среднего: её стандартное отклонение примерно в 1,35 раза больше. Гистограмма медиан более дискретна и нерегулярна, поскольку медиана принимает значения из ограниченного набора серединных порядковых статистик. Среднее использует все значения выборки и потому меняется плавнее.")

p("Выводы", "Heading1")
p("Проведены подготовка и описание данных, расчёт числовых характеристик и корреляций, визуализация распределений и связей, построение ЭФР и бутстреп-анализ. Синтетические выборки подтвердили ожидаемые формы распределений, а визуализация C показала ограничение описания бимодальных данных только средним. В Iris размеры лепестка хорошо разделяют setosa и остальные виды; versicolor и virginica различимы менее полно. Все программы, таблицы, PNG и автономные HTML-графики сохранены вместе с отчётом.")

doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(ROOT / "report.pdf")
