import os
import unicodedata
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


def load_pdfs(folder):
    """폴더의 PDF 파일을 이름(NFC 정규화) 순으로 읽어 쪽별 텍스트 목록을 반환한다."""
    files = []
    for entry in os.listdir(folder):
        full_path = os.path.join(folder, entry)
        if os.path.isfile(full_path) and entry.lower().endswith('.pdf'):
            norm_name = unicodedata.normalize('NFC', entry)
            files.append((norm_name, full_path))

    files.sort(key=lambda item: item[0])

    pages = []
    for norm_name, full_path in files:
        reader = PdfReader(full_path)
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ''
            text = ' '.join(raw_text.split())
            pages.append({
                'file': norm_name,
                'page': page_num,
                'text': text,
            })
    return pages


def make_chunks(pages, size=300, overlap=50):
    """쪽별 텍스트를 한 쪽 안에서 size 글자씩, overlap 글자 겹치게 청크로 나눈다."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('size는 0보다 크고 overlap은 0 이상 size 미만이어야 합니다.')

    step = size - overlap
    chunks = []
    for p in pages:
        text = p['text']
        if not text:
            continue
        file_name = unicodedata.normalize('NFC', p['file'])
        stem = os.path.splitext(file_name)[0]
        start = 0
        seq = 1
        while start < len(text):
            chunk_text = text[start:start + size]
            chunks.append({
                'id': f"{stem}-p{p['page']}-{seq}",
                'file': file_name,
                'page': p['page'],
                'text': chunk_text,
            })
            if start + size >= len(text):
                break
            start += step
            seq += 1
    return chunks


def build_index(chunks):
    """청크 텍스트 목록으로 문자 2-gram(char_wb) TF-IDF 색인을 생성한다."""
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 2))
    matrix = vectorizer.fit_transform([c['text'] for c in chunks])
    return {
        'vectorizer': vectorizer,
        'matrix': matrix,
        'chunks': chunks,
    }


def search(index, question, k=3):
    """질문과 코사인 유사도가 높은 청크 k개를 점수 내림차순으로 반환한다."""
    q_vec = index['vectorizer'].transform([question])
    scores = (index['matrix'] @ q_vec.T).toarray().ravel()
    order = np.argsort(-scores, kind='stable')[:k]
    return [
        {
            'chunk': index['chunks'][i],
            'score': round(float(scores[i]), 4),
        }
        for i in order
    ]


def build_prompt(question, results):
    """질문과 검색 결과를 바탕으로 RAG 프롬프트를 생성한다."""
    sources = '\n'.join(
        f"[{i}] ({r['chunk']['file']} p.{r['chunk']['page']}) {r['chunk']['text']}"
        for i, r in enumerate(results, start=1)
    )
    return (
        '[시스템] 너는 포켓몬 정보 도우미다.\n'
        '아래 <자료>에 있는 내용만 근거로 답하라.\n'
        '자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다"라고 말하라.\n'
        '각 문장 끝에 근거 자료 번호를 [1]처럼 붙여라.\n\n'
        '<자료>\n'
        f'{sources}\n'
        '</자료>\n\n'
        f'[질문] {question}'
    )
