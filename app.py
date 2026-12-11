import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# цвет столбцов на всех графиках
BAR_COLOR = '#257de0'
WEEKDAYS = ['Понедельник', 'Вторник', 'Среда', 'Четверг',
            'Пятница', 'Суббота', 'Воскресенье']
# для фраз вида «пришлось на пятницу»
WEEKDAYS_ON = {'Понедельник': 'понедельник', 'Вторник': 'вторник',
               'Среда': 'среду', 'Четверг': 'четверг',
               'Пятница': 'пятницу', 'Суббота': 'субботу',
               'Воскресенье': 'воскресенье'}


# ---------- 1. Загрузка данных ----------

@st.cache_data
def load_data():
    """Загружает три CSV-файла из папки проекта."""
    orders = pd.read_csv('orders.csv')
    users = pd.read_csv('users.csv')
    items = pd.read_csv('items.csv')
    return orders, users, items


# ---------- 2. Объединение таблиц ----------

def merge_data(orders, users, items):
    """Заказы + пользователи (по user_id) + товары (по item_id).
    left join: сохраняем все заказы, даже если не нашёлся пользователь
    или товар — такие пропуски обработаем на этапе очистки."""
    df = orders.merge(users, on='user_id', how='left')
    df = df.merge(items, on='item_id', how='left')
    return df


# ---------- 3. Очистка данных ----------

def clean_data(df):
    """Обрабатывает пропуски и приводит типы."""
    df = df.copy()

    # текстовые поля: неизвестные значения заполняем 'Unknown'
    text_columns = ['user_name', 'city', 'user_segment',
                    'item_name', 'category', 'supplier']
    for column in text_columns:
        df[column] = df[column].fillna('Unknown')

    # даты — в datetime, числа — в числовой тип
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
    df['registration_date'] = pd.to_datetime(df['registration_date'],
                                             errors='coerce')
    df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
    df['price_per_unit'] = pd.to_numeric(df['price_per_unit'],
                                         errors='coerce')

    # без даты, количества или цены заказ посчитать нельзя — удаляем
    df = df.dropna(subset=['order_date', 'quantity', 'price_per_unit'])

    # выручка по строке заказа и день недели
    df['revenue'] = df['quantity'] * df['price_per_unit']
    df['weekday'] = df['order_date'].dt.dayofweek.map(
        lambda day: WEEKDAYS[day])
    return df


# ---------- 4. Расчёт показателей ----------

def get_metrics(df):
    """Количество заказов, выручка, уникальные пользователи, средний чек."""
    orders_count = df['order_id'].nunique()
    total_revenue = df['revenue'].sum()
    users_count = df['user_id'].nunique()
    if orders_count > 0:
        average_check = total_revenue / orders_count
    else:
        average_check = 0
    return orders_count, total_revenue, users_count, average_check


def get_top_items(df, n=10):
    """Топ-n товаров по выручке."""
    result = df.groupby('item_name')['revenue'].sum()
    return result.sort_values(ascending=False).head(n)


def get_revenue_by_category(df):
    """Выручка по категориям, от большей к меньшей."""
    result = df.groupby('category')['revenue'].sum()
    return result.sort_values(ascending=False)


def get_orders_by_weekday(df):
    """Количество заказов по дням недели (все 7 дней, по порядку)."""
    result = df.groupby('weekday')['order_id'].nunique()
    return result.reindex(WEEKDAYS, fill_value=0)


def format_rub(value):
    """12345.6 -> '12 346 ₽'"""
    return f'{value:,.0f} ₽'.replace(',', ' ')


# ---------- 5. Графики ----------

def style_axes(ax):
    """Убираем лишние рамки, сетку делаем бледной."""
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#e0e0e0', linewidth=0.8)
    ax.set_axisbelow(True)


def plot_top_items(top_items):
    fig, ax = plt.subplots(figsize=(8, 5))
    # переворачиваем, чтобы лидер был сверху
    ax.barh(top_items.index[::-1], top_items.values[::-1], color=BAR_COLOR)
    ax.set_xlabel('Выручка, ₽')
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_categories(revenue_by_category):
    shares = revenue_by_category / revenue_by_category.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(shares.index[::-1], shares.values[::-1], color=BAR_COLOR)
    # подписываем долю в процентах у конца каждого столбца
    for i, value in enumerate(shares.values[::-1]):
        ax.text(value + 0.5, i, f'{value:.1f}%', va='center', fontsize=9)
    ax.set_xlabel('Доля в общей выручке, %')
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_weekdays(orders_by_weekday):
    fig, ax = plt.subplots(figsize=(8, 4))
    short_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    ax.bar(short_names, orders_by_weekday.values, color=BAR_COLOR)
    ax.set_ylabel('Количество заказов')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e0e0e0', linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ---------- 6. Дашборд ----------

st.set_page_config(page_title='Анализ интернет-магазина', layout='wide')
st.title('Анализ эффективности работы интернет-магазина')

orders, users, items = load_data()
merged = merge_data(orders, users, items)
df = clean_data(merged)

# фильтры в боковой панели — действуют на все вкладки, кроме выводов
st.sidebar.header('Фильтры')
all_categories = sorted(df['category'].unique())
selected_categories = st.sidebar.multiselect(
    'Категории товаров', all_categories, default=all_categories)

min_date = df['order_date'].min().date()
max_date = df['order_date'].max().date()
date_range = st.sidebar.date_input(
    'Период', value=(min_date, max_date),
    min_value=min_date, max_value=max_date)

# пока выбрана только одна дата, считаем период из одного дня
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range[0] if date_range else min_date

filtered = df[
    df['category'].isin(selected_categories)
    & (df['order_date'].dt.date >= start_date)
    & (df['order_date'].dt.date <= end_date)
]

tab_raw, tab_metrics, tab_charts, tab_conclusions = st.tabs(
    ['Сырые данные', 'Ключевые показатели',
     'Визуализация', 'Аналитические выводы'])

# --- 6.1 Сырые данные ---
with tab_raw:
    st.subheader('Объединённая таблица: заказы + пользователи + товары')
    st.write(f'Строк после фильтров: {len(filtered)} из {len(df)}')
    st.dataframe(filtered, width='stretch')

    with st.expander('Проверка качества данных'):
        st.write('Пропуски в объединённой таблице до очистки:')
        st.dataframe(merged.isnull().sum().rename('пропусков'))
        st.write('Типы данных после очистки:')
        st.dataframe(df.dtypes.astype(str).rename('тип'))

# если фильтры убрали все строки, показывать нечего
if filtered.empty:
    for tab in (tab_metrics, tab_charts):
        with tab:
            st.warning('По выбранным фильтрам нет заказов. '
                       'Измените категории или период.')
else:
    # --- 6.2 Ключевые показатели ---
    with tab_metrics:
        orders_count, total_revenue, users_count, average_check = \
            get_metrics(filtered)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Заказов', orders_count)
        col2.metric('Общая выручка', format_rub(total_revenue))
        col3.metric('Уникальных пользователей', users_count)
        col4.metric('Средний чек', format_rub(average_check))

    # --- 6.3 Визуализация ---
    with tab_charts:
        st.subheader('Топ-10 товаров по выручке')
        st.pyplot(plot_top_items(get_top_items(filtered)))

        st.subheader('Выручка по категориям товаров')
        st.pyplot(plot_categories(get_revenue_by_category(filtered)))

        st.subheader('Количество заказов по дням недели')
        st.pyplot(plot_weekdays(get_orders_by_weekday(filtered)))

# --- 6.4 Аналитические выводы (по всем данным, без фильтров) ---
with tab_conclusions:
    st.subheader('Аналитические выводы')
    st.caption('Выводы считаются по всем данным, без учёта фильтров.')

    orders_count, total_revenue, users_count, average_check = get_metrics(df)
    categories = get_revenue_by_category(df)
    top_category = categories.index[0]
    top_category_share = categories.iloc[0] / categories.sum() * 100
    top_items = get_top_items(df)
    weekdays = get_orders_by_weekday(df)
    top_weekday = weekdays.idxmax()
    # сколько раз каждый день недели встречается в периоде
    days = df['order_date'].dt.normalize().drop_duplicates()
    day_counts = days.dt.dayofweek.map(lambda day: WEEKDAYS[day])
    day_counts = day_counts.value_counts().reindex(WEEKDAYS, fill_value=0)
    # среднее число заказов за один такой день
    avg_per_day = (weekdays / day_counts.replace(0, 1)).round(1)
    top2_share = top_items.iloc[:2].sum() / total_revenue * 100
    period_start = df['order_date'].min().strftime('%d.%m.%Y')
    period_end = df['order_date'].max().strftime('%d.%m.%Y')

    st.markdown(f"""
1. **Основная выручка приходится на категорию «{top_category}»** —
   {format_rub(categories.iloc[0])}, это {top_category_share:.0f}% всей
   выручки. Остальные категории заметно отстают: на втором месте
   «{categories.index[1]}» ({format_rub(categories.iloc[1])}).

2. **Лидер продаж — «{top_items.index[0]}»**: {format_rub(top_items.iloc[0])}
   выручки. На втором месте «{top_items.index[1]}»
   ({format_rub(top_items.iloc[1])}). Эти два товара вместе дают
   {top2_share:.0f}% всей выручки.

3. **Пика заказов по выходным нет.** Больше всего заказов пришлось на
   {WEEKDAYS_ON[top_weekday]} ({weekdays.max()}), но в периоде
   {period_start}–{period_end} этот день недели встречается
   {day_counts[top_weekday]} раза, а некоторые другие — только один раз.
   Если посчитать среднее за один день, то в любой день недели получается
   от {avg_per_day.min()} до {avg_per_day.max()} заказов, то есть нагрузка
   почти одинаковая. Для надёжного вывода нужны данные за несколько недель.

4. **Общие показатели за период**: {orders_count} заказов от
   {users_count} покупателей на {format_rub(total_revenue)}, средний чек —
   {format_rub(average_check)}. Многие покупатели сделали больше одного
   заказа: заказов в {orders_count / users_count:.1f} раза больше,
   чем покупателей.

**Рекомендация:** продажи держатся на категории «{top_category}»,
поэтому стоит развивать другие категории (например, акциями и подборками
товаров), чтобы снизить зависимость выручки от нескольких дорогих позиций.
""")
