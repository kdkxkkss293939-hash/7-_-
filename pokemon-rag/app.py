import importlib
import io
import os
import sys
import unicodedata

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pypdf import PdfReader
import streamlit as st

import analysis
import rag

ROOT = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(ROOT, 'docs', 'pdf')
CSV_PATH = os.path.join(ROOT, 'data', 'pokemon.csv')
TESTS_DIR = os.path.join(ROOT, 'tests')
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from check import run_cases  # noqa: E402

RADAR_STATS = ['HP', '공격', '방어', '특수공격', '특수방어', '스피드']
AMBIGUOUS_TYPES = {'물', '풀', '독', '땅', '악'}


@st.cache_data
def get_pages(folder):
    return rag.load_pdfs(folder)


@st.cache_data
def get_chunks(pages):
    return rag.make_chunks(pages)


@st.cache_resource
def get_index(chunks):
    return rag.build_index(chunks)


@st.cache_data
def get_df(path):
    return analysis.load_data(path)


def extract_uploaded_pages(uploaded_files):
    pages = []
    for uf in uploaded_files:
        norm_name = unicodedata.normalize('NFC', uf.name)
        reader = PdfReader(io.BytesIO(uf.getvalue()))
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ''
            text = ' '.join(raw_text.split())
            pages.append({
                'file': norm_name,
                'page': page_num,
                'text': text,
            })
    return pages


def detect_stat(question):
    for stat in ['특수공격', '특수방어', 'HP', '공격', '방어', '스피드', '총합']:
        if stat in question:
            return stat
    if any(kw in question for kw in ['빠르', '빨라', '속도']):
        return '스피드'
    if '체력' in question:
        return 'HP'
    return '총합'


def detect_type(question):
    for t in analysis.TYPES:
        if t in AMBIGUOUS_TYPES:
            if f'{t} 타입' in question or f'{t}타입' in question:
                return t
        elif t in question:
            return t
    return None


def make_radar_fig(traces, title):
    fig = go.Figure()
    for name, values in traces:
        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=RADAR_STATS + [RADAR_STATS[0]],
                fill='toself',
                name=name,
            )
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title=title,
        showlegend=True,
    )
    return fig


st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
st.title('포켓몬 문서 RAG')

base_pages = get_pages(PDF_DIR)
with st.sidebar:
    uploaded_files = st.file_uploader(
        'PDF 올리기',
        type=['pdf'],
        accept_multiple_files=True,
    )

extra_pages = extract_uploaded_pages(uploaded_files) if uploaded_files else []
pages = base_pages + extra_pages
chunks = get_chunks(pages)
index = get_index(chunks)
df = get_df(CSV_PATH)

with st.sidebar:
    pdf_count = len({p['file'] for p in pages})
    st.write(f'검색 대상: PDF {pdf_count}개 · {len(pages)}쪽 · 청크 {len(chunks)}개')

tab_chat, tab_docs, tab_stats, tab_test = st.tabs(
    ['채팅 RAG', '문서와 청크', '전체 통계', '자체 테스트']
)

with tab_chat:
    question = st.chat_input('포켓몬에 대해 질문하세요')
    if question:
        with st.chat_message('user'):
            st.write(question)

        col_rag, col_ans = st.columns([3, 2])
        with col_rag:
            results = rag.search(index, question, k=3)
            st.subheader('① 검색한 청크 3개')
            search_rows = [
                {
                    '순위': idx,
                    '출처(파일 · 쪽)': f"{r['chunk']['file']} p.{r['chunk']['page']}",
                    '청크 id': r['chunk']['id'],
                    '점수': r['score'],
                    '내용': r['chunk']['text'],
                }
                for idx, r in enumerate(results, start=1)
            ]
            st.dataframe(
                pd.DataFrame(search_rows),
                hide_index=True,
                width='stretch',
                column_config={
                    '내용': st.column_config.TextColumn('내용', width='large'),
                },
            )

            prompt = rag.build_prompt(question, results)
            st.subheader('② RAG 프롬프트')
            st.code(prompt, language=None)

        with col_ans:
            st.subheader('③ 정답 확인 (CSV)')
            stat = detect_stat(question)
            st.caption(f'기준 능력치: {stat}')
            found_names = analysis.find_pokemon(df, question)

            if found_names:
                traces = []
                for name in found_names:
                    row = df[df['이름'] == name].iloc[0]
                    rank_info = analysis.stat_rank(df, name, stat)
                    st.metric(
                        label=f"{name} ({stat})",
                        value=int(row[stat]),
                        delta=f"{rank_info['순위']}위 (상위 {rank_info['상위%']}%)",
                    )
                    traces.append((name, [int(row[s]) for s in RADAR_STATS]))
                st.plotly_chart(
                    make_radar_fig(traces, '여섯 능력치 레이더'),
                    width='stretch',
                    key='chat_pokemon_radar',
                )
            else:
                found_type = detect_type(question)
                if found_type:
                    t_count = int(analysis.type_counts(df)[found_type])
                    t_mean = float(analysis.type_stat_mean(df, stat)[found_type])
                    all_mean = round(float(df[stat].mean()), 1)

                    m1, m2, m3 = st.columns(3)
                    m1.metric(f'{found_type} 타입 수', f'{t_count}종')
                    m2.metric(f'{found_type} {stat} 평균', t_mean)
                    m3.metric(f'전체 {stat} 평균', all_mean)

                    t_radar = [float(analysis.type_stat_mean(df, s)[found_type]) for s in RADAR_STATS]
                    all_radar = [round(float(df[s].mean()), 1) for s in RADAR_STATS]
                    st.plotly_chart(
                        make_radar_fig(
                            [(f'{found_type} 평균', t_radar), ('전체 평균', all_radar)],
                            f'{found_type} 타입 평균 대 전체 평균',
                        ),
                        width='stretch',
                        key='chat_type_radar',
                    )

                    type_df = df[(df['타입1'] == found_type) | (df['타입2'] == found_type)]
                    top5 = (
                        type_df.sort_values(stat, ascending=False)
                        .head(5)[['이름', '구분', stat]]
                        .rename(columns={stat: '값'})
                    )
                    st.write(f'{found_type} 타입 {stat} 상위 5')
                    st.dataframe(top5, hide_index=True, width='stretch')
                else:
                    st.info('질문에서 포켓몬 이름이나 타입을 찾지 못했습니다. 포켓몬 이름 또는 타입을 포함해 질문해 보세요.')

with tab_docs:
    counts = {}
    for p in pages:
        counts[p['file']] = counts.get(p['file'], 0) + 1

    chunk_counts = {}
    for c in chunks:
        chunk_counts[c['file']] = chunk_counts.get(c['file'], 0) + 1

    summary_rows = [
        {'문서': name, '쪽 수': cnt, '청크 수': chunk_counts.get(name, 0)}
        for name, cnt in counts.items()
    ]
    summary_rows.append({'문서': '전체', '쪽 수': len(pages), '청크 수': len(chunks)})
    st.subheader('PDF 별 쪽 수 및 청크 수')
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width='stretch')

    if pages:
        col1, col2 = st.columns([2, 1])
        with col1:
            selected_file = st.selectbox('문서 선택', list(counts.keys()))
        file_pages = [p for p in pages if p['file'] == selected_file]
        with col2:
            selected_page = st.selectbox('쪽 선택', [p['page'] for p in file_pages])

        matched = next((p for p in file_pages if p['page'] == selected_page), None)
        if matched is not None:
            st.subheader(f"{matched['file']} — {matched['page']}쪽")
            st.text_area(
                '추출한 글',
                value=matched['text'],
                height=240,
                disabled=True,
                key=f"page_text_{matched['file']}_{matched['page']}",
            )

            page_chunks = [
                {
                    '청크 id': c['id'],
                    '글자 수': len(c['text']),
                    '내용': c['text'],
                }
                for c in chunks
                if c['file'] == selected_file and c['page'] == selected_page
            ]
            st.subheader('고른 쪽의 청크')
            st.dataframe(
                pd.DataFrame(page_chunks),
                hide_index=True,
                width='stretch',
                column_config={
                    '내용': st.column_config.TextColumn('내용', width='large'),
                },
            )

    n_chunks, n_terms = index['matrix'].shape
    st.write(f'색인: 청크 {n_chunks}개 × 글자 조각 {n_terms}종')

with tab_stats:
    total_pokemon = len(df)
    single_type_count = int((df['타입2'].isna() | (df['타입2'] == '')).sum())
    total_stats = analysis.stat_stats(df, '총합')
    atk_def_corr = analysis.stat_corr(df, '공격', '방어')

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('포켓몬 수', f'{total_pokemon}종')
    k2.metric('타입이 하나인 포켓몬 수', f'{single_type_count}종')
    k3.metric('총합 평균', total_stats['평균'])
    k4.metric('공격과 방어의 상관계수', atk_def_corr)

    c1, c2 = st.columns(2)
    with c1:
        gubun_counts = df['구분'].value_counts().reset_index()
        gubun_counts.columns = ['구분', '수']
        fig_donut = px.pie(
            gubun_counts,
            names='구분',
            values='수',
            hole=0.4,
            title='구분 비율',
        )
        st.plotly_chart(fig_donut, width='stretch', key='stats_donut')

    with c2:
        t_counts = analysis.type_counts(df)
        treemap_df = pd.DataFrame({'타입': t_counts.index, '포켓몬 수': t_counts.values})
        fig_tree = px.treemap(
            treemap_df,
            path=['타입'],
            values='포켓몬 수',
            title='타입별 포켓몬 수',
        )
        st.plotly_chart(fig_tree, width='stretch', key='stats_treemap')

    c3, c4 = st.columns(2)
    with c3:
        selected_type = st.selectbox('레이더 차트 타입 선택', analysis.TYPES, key='stats_type_select')
        t_radar = [float(analysis.type_stat_mean(df, s)[selected_type]) for s in RADAR_STATS]
        all_radar = [round(float(df[s].mean()), 1) for s in RADAR_STATS]
        fig_radar = make_radar_fig(
            [(f'{selected_type} 평균', t_radar), ('전체 평균', all_radar)],
            f'{selected_type} 타입 평균 대 전체 평균',
        )
        st.plotly_chart(fig_radar, width='stretch', key='stats_radar')

    with c4:
        fig_scatter = px.scatter(
            df,
            x='공격',
            y='방어',
            color='구분',
            hover_name='이름',
            title='공격 · 방어 산점도',
        )
        st.plotly_chart(fig_scatter, width='stretch', key='stats_scatter')

with tab_test:
    if st.button('자체 테스트 실행'):
        importlib.reload(rag)
        rows = run_cases(rag, analysis, ROOT)
        passed = sum(1 for r in rows if r['ok'])
        total = len(rows)
        st.info(f'{passed}/{total} 통과')

        table_rows = [
            {
                '번호': r['no'],
                '단계': r['stage'],
                '확인하는 것': r['what'],
                '실제 결과': r['got'],
                '판정': '통과' if r['ok'] else '실패',
            }
            for r in rows
        ]
        st.dataframe(
            pd.DataFrame(table_rows),
            hide_index=True,
            width='stretch',
            column_config={
                '확인하는 것': st.column_config.TextColumn('확인하는 것', width='large'),
                '실제 결과': st.column_config.TextColumn('실제 결과', width='large'),
            },
        )

st.divider()
st.caption('7조')
