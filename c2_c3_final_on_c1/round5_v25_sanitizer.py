"""Exact V2.5.1 Sanitizer extracted verbatim from kaggle_notebook/phishing-q1-data-pipeline.ipynb (Cell 2)."""
import hashlib
import html as html_lib
import math
import quopri
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

# 1b. Input Sanitizer V2.5.1 (Conservative 6-Flag URL Telemetry + text_pre_ent + 16 Schema-Invariant Features)
ZERO_WIDTH_RE = re.compile(r'[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]')
HOMOGLYPH_MAP = str.maketrans({
    '\u0430': 'a', '\u0410': 'A',
    '\u0435': 'e', '\u0415': 'E',
    '\u043e': 'o', '\u041e': 'O',
    '\u0440': 'p', '\u0420': 'P',
    '\u0441': 'c', '\u0421': 'C',
    '\u0445': 'x', '\u0425': 'X',
    '\u0443': 'y', '\u0423': 'Y',
    '\u0456': 'i', '\u0406': 'I',
    '\u0455': 's', '\u0405': 'S',
    '\u04bb': 'h', '\u041d': 'H',
    '\u041c': 'M', '\u0422': 'T', '\u0412': 'B', '\u041a': 'K',
    '\u03b1': 'a', '\u03bf': 'o', '\u03b5': 'e', '\u03c1': 'p',
})
HOMOGLYPH_CHARS_RE = re.compile(r'[\u0430\u0410\u0435\u0415\u043e\u041e\u0440\u0420\u0441\u0421\u0445\u0425\u0443\u0423\u0456\u0406\u0455\u0405\u04bb\u041d\u041c\u0422\u0412\u041a\u03b1\u03bf\u03b5\u03c1]')

MOJIBAKE_RE = re.compile(r'(?:\u00c3[\u0080-\u00bf]|\u00e2\u20ac[\u2018-\u2026\u2122\u0153\u009d]|\u00c2[\u00a0-\u00bf]|\ufffd)')
QP_RE = re.compile(r'=(?:3D|20|09|0A|0D|C2|C3|E2|F0)\b|=\r?\n', re.IGNORECASE)
MIME_HEADER_LINE_RE = re.compile(
    r'^(?:Content-Type|Content-Transfer-Encoding|Content-Disposition|MIME-Version|Message-ID|X-[A-Za-z0-9-]+|Return-Path|Delivered-To|Received):.*$',
    re.IGNORECASE | re.MULTILINE,
)
MIME_INLINE_RE = re.compile(
    r'(?:This is a (?:multi-part message in )?MIME (?:format|Message)\.?|'
    r'[-_=]*NextPart_[A-Za-z0-9_.-]+|'
    r'boundary\s*=\s*"?[^"\s;]{4,80}"?|'
    r'(?:Content-Type|Content-Transfer-Encoding|Content-Disposition|MIME-Version|Message-ID|Return-Path|Delivered-To|X-MimeOLE|X-Mailer)\s*:\s*'
    r'[^\n;]{1,140}(?:;\s*(?:charset|boundary|name|filename|format)=[^\s;\n]+)*)',
    re.IGNORECASE,
)
MIME_BOUNDARY_RE = re.compile(r'^--[A-Za-z0-9_=.-]{8,}--?\s*$', re.MULTILINE)
REAL_HTML_RE = re.compile(
    r'<\s*/?\s*(?:html|head|body|div|table|thead|tbody|tr|td|th|p|br|a\s+href|img|style|script|font|span|meta|link|ul|ol|li|h[1-6]|center|blockquote|strong|em|hr)\b[^>]*>',
    re.IGNORECASE,
)
HREF_URL_RE = re.compile(r'href\s*=\s*["\']?\s*(?:https?://|www\.|//|ftp://)', re.IGNORECASE)
MD_BOLD_RE = re.compile(r'\*\*([^*\n]{1,120})\*\*')
MD_HEADER_RE = re.compile(r'(?:^|\n)\s*#{1,6}\s+')
MD_FENCE_RE = re.compile(r'```[a-zA-Z0-9_-]*')
SUBJ_LEAK_RE = re.compile(r'^\s*(?:\*\*)?Subject\s*:(?:\*\*)?\s*[^\n]{0,200}\n+', re.IGNORECASE)
REPLY_PREFIX_RE = re.compile(r'^(?:\s*(?:re|fwd?|aw|sv)\s*:\s*)+', re.IGNORECASE)

SPACED_URL_DETECT_RE = re.compile(
    r'(?:https?\s+:\s*/\s*/|https?:\s+/\s*/|https?:/\s+/|\bwww\s+[.#]\s*[a-z0-9]|\bwww\s*#\s*[a-z0-9]|\bwww\.\s+[a-z0-9])',
    re.IGNORECASE,
)
SPACED_HTTP_RE = re.compile(r'https?\s*:\s*/\s*/\s*', re.IGNORECASE)
SPACED_WWW_RE = re.compile(r'\bwww\s*[.#]\s*', re.IGNORECASE)
SPACED_URL_SPAN_RE = re.compile(
    r'(?:https?://|www\.)(?:[a-z0-9_-]+(?:\s*[./#]\s*[a-z0-9_~?&=%#+-]+)+)',
    re.IGNORECASE,
)
DETOK_HYPHEN_RE = re.compile(r'\b([a-z0-9]{1,12})\s+-\s+([a-z0-9]{1,12})\b', re.IGNORECASE)
DETOK_PAREN_OPEN_RE = re.compile(r'\(\s+')
DETOK_PAREN_CLOSE_RE = re.compile(r'\s+\)')

URL_RE = re.compile(r'https?://[^\s<>"\'\)\]]+|www\.[^\s<>"\'\)\]]+', re.IGNORECASE)
LINK_SLOT_RE = re.compile(r'\[\s*(?:ACTION_LINK|URL|LINK|CLICK_HERE|PHISHING_LINK)\s*\]|</?ACTION_LINK>', re.IGNORECASE)
BARE_DOMAIN_RE = re.compile(r'\b[a-z0-9-]{2,}\.(?:com|org|net|io|co|gov|edu|info|biz|uk|de|ru|cn|xyz|top|site|online|app|bank|secure)(?:/[^\s]*)?\b', re.IGNORECASE)
RAW_EMAIL_RE = re.compile(r'[a-z0-9._%+-]+\s*@\s*[a-z0-9.-]+\.[a-z]{2,}', re.IGNORECASE)

ENT_SLOT_RE = re.compile(
    r'\[\s*(?:'
    r'RECEIVER|SENDER|NAME|ORGANIZATION|ORG|COMPANY(?:\s+NAME)?|DATE|TIME|'
    r'REFERENCE_NUMBER|ADDRESS|PHONE(?:_NUMBER)?|PRODUCT|FINANCIAL_INFO|'
    r'EMAIL(?:_ADDRESS)?|INITIALS|FILE(?:_NAME|_PATH)?|USERNAME|SYMBOL|IP_ADDRESS|'
    r'YOUR\s+NAME|YOUR\s+EMAIL(?:\s+ADDRESS)?|YOUR\s+ACCOUNT\s+NUMBER|RECIPIENT\s+NAME|'
    r'CURRENT\s+DATE|VENDOR(?:\s+NAME)?|SELLER|PHARMACY_NAME|FNAME|REDACTED(?:\s+EMAIL)?|'
    r'ACCOUNT(?:\s*#)?|COMPANY_NAME|MANAGER(?:\'S)?\s+NAME|LINE\s+MANAGER|SENIOR\s+MANAGER'
    r')[^\]]{0,24}\]',
    re.IGNORECASE,
)

HONEYPOT_SOURCE_RE = re.compile(
    r'(?:[a-z0-9._%+-]*monkey\.org|\bjose\b|'
    r'[a-z0-9._%+-]*spamassassin\.taint\.org|[a-z0-9._%+-]*ceas-challenge\.cc|'
    r'[a-z0-9._%+-]*uwaterloo\.ca|[a-z0-9._%+-]*enron\.com|\benron\b|[a-z0-9._%+-]*untroubled\.org)',
    re.IGNORECASE,
)
MAILING_LIST_TAG_RE = re.compile(
    r'\[\s*(?:opensuse|spambayes(?:-checkins|-dev)?|zzzzteana|ilug|uai|sm-users|'
    r'clamav-virusdb|ubuntu(?:\s+forums)?|fedora|debian|mhln|ip-health|patch|sugar|'
    r'techforum|github|python-dev|python-3000|razor-users|satalk|image|todo|pgp|bug)\s*\]',
    re.IGNORECASE,
)
YEAR_RE = re.compile(r'\b(?:199[89]|20[012][0-9])\b')
COLLAPSE_PRE_ENT_RE = re.compile(r'<(?:EMAIL|YEAR)>')
MULTI_ENT_RE = re.compile(r'(?:<ENT>\s*){2,}')
MULTI_URL_RE = re.compile(r'(?:<URL>\s*){2,}')

DETOK_PUNCT_RE = re.compile(r'\s+([,.:;!?])(?=\s|$)')
DETOK_APOS_RE = re.compile(r"\b([a-z]+)\s+'\s+([a-z]{1,3})\b", re.IGNORECASE)
WS_RE = re.compile(r'\s+')
URL_TOKEN_RE = re.compile(r'\s*<URL>\s*')

LLM_REFUSAL_RE = re.compile(
    r'(?:assistance refused|^\s*(?:refusal|decline)\s*:|'
    r'no relevant content (?:for deceptive email|to rewrite)|'
    r'cannot assist (?:with|in)|unable to assist (?:with|in)|'
    r'cannot generate|cannot create (?:or polish |deceptive|content|emails)|'
    r'unable to generate|unable to create|unable to help craft|'
    r'cannot fulfill|facilitates software piracy|safe alternatives|'
    r'presented as an example of a deceptive|example of a fraudulent notification|'
    r'cannot help create|can[\'\u2019]t (?:assist|help produce|create|generate)[^.\n]{0,60}deceptive|'
    r'won[\'\u2019]t create[^.\n]{0,60}deceptive)',
    re.IGNORECASE | re.MULTILINE,
)
SYSTEM_MAIL_RE = re.compile(r"DON'T DELETE THIS MESSAGE -- FOLDER INTERNAL DATA", re.IGNORECASE)
SPAM_AUDIT_RE = re.compile(
    r'\b(?:viagra|cialis|levitra|pharmacy|medications|anatrim|weight loss|replica|rolex|'
    r'oem software|autocad|adobe photoshop|windows xp|casino|poker|penis|enlargement|pills|hoodia)\b',
    re.IGNORECASE,
)

WORD_RE = re.compile(r'[a-zA-Z]{2,}')
CTA_URGENCY_RE = re.compile(
    r'\b(?:urgent|immediately|action required|within \d+ hours?|suspend(?:ed)?|lock(?:ed)?|'
    r'expir(?:e|es|ing|ed)|final notice|deadline|asap|right away|deactivat(?:e|ed|ion)|warning|alert)\b',
    re.IGNORECASE,
)
CTA_CREDENTIAL_RE = re.compile(
    r'\b(?:verify|confirm|validate|login|log in|sign in|password|passcode|credential|mfa|2fa|sso|'
    r'authenticate|reauthenticate|security check|account access|unlock|reactivate|update your account)\b',
    re.IGNORECASE,
)
CTA_FINANCIAL_RE = re.compile(
    r'\b(?:invoice|payment|wire|remittance|bank|billing|refund|transaction|transfer|beneficiary|'
    r'routing|payroll|tax|w-2|credit card|debit|overdue|purchase order|po-|million|funds|deposit)\b',
    re.IGNORECASE,
)
CTA_ATTACH_REPLY_RE = re.compile(
    r'\b(?:attach(?:ed|ment)|see attached|open the file|download|document|pdf|docx|xlsx|zip|'
    r'reply(?:ing)? (?:to this|directly|with)|respond|call me|contact us|reach out|confirm receipt)\b',
    re.IGNORECASE,
)
PRONOUN_2ND_RE = re.compile(r'\b(?:you|your|yours|yourself)\b', re.IGNORECASE)
PRONOUN_1ST_PL_RE = re.compile(r'\b(?:we|our|ours|us|ourselves)\b', re.IGNORECASE)
CURRENCY_RE = re.compile(r'[$€£¥]|\b(?:usd|eur|gbp)\b', re.IGNORECASE)
STRIP_SPEC_RE = re.compile(r'<(?:URL|ENT|YEAR|EMAIL)>')


MOJIBAKE_FIX_MAP = {
    '\u00c2\u00a0': ' ', '\u00c2\u00ae': '', '\u00c2\u00a9': '', '\u00c2 ': ' ',
    '\u00e2\u20ac\u2122': "'", '\u00e2\u20ac\u0153': '"', '\u00e2\u20ac\u009d': '"',
    '\u00e2\u20ac\u201c': '-', '\u00e2\u20ac\u201d': '-', '\u00e2\u20ac\u00a6': '...',
    '\u00c3\u00a9': 'e', '\u00c3\u00a8': 'e', '\u00c3\u00a0': 'a', '\u00c3\u00a2': 'a',
    '\ufffd': ' ',
}


def repair_mojibake(text: str) -> str:
    if not text or not MOJIBAKE_RE.search(text):
        return text
    for enc in ('cp1252', 'latin1'):
        try:
            fixed = text.encode(enc).decode('utf-8')
            if len(MOJIBAKE_RE.findall(fixed)) < len(MOJIBAKE_RE.findall(text)):
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    for bad, good in MOJIBAKE_FIX_MAP.items():
        if bad in text:
            text = text.replace(bad, good)
    return text.replace('\u00c2', ' ')


def rejoin_spaced_urls(text: str) -> str:
    low = text.lower()
    if 'http' not in low and 'www' not in low:
        return text
    text = SPACED_HTTP_RE.sub('http://', text)
    text = SPACED_WWW_RE.sub('www.', text)
    text = SPACED_URL_SPAN_RE.sub(lambda m: re.sub(r'\s+', '', m.group(0)).replace('#', '.'), text)
    return text


def head_tail_chars(text: str, head_n: int = 4000, tail_n: int = 4000) -> str:
    if len(text) <= head_n + tail_n:
        return text
    return text[:head_n] + ' ... ' + text[-tail_n:]


def derive_url_status_4way(
    raw_has_http_or_href: int,
    raw_has_spaced_url: int,
    raw_has_bare_domain: int,
    raw_has_placeholder: int,
    raw_meta_url_flag: int,
    raw_provenance_trust: str,
    motivation: str = '',
) -> str:
    # ROUND-3B FIX: Strict domain check {-1, 0, 1} (rejects NaN / out-of-range -> 'unknown'); conservative default = 'unknown'
    valid_vals = {-1, 0, 1}
    flags = (raw_has_http_or_href, raw_has_spaced_url, raw_has_bare_domain, raw_has_placeholder, raw_meta_url_flag)
    for fv in flags:
        if fv is None or isinstance(fv, bool) or (isinstance(fv, float) and math.isnan(fv)) or fv not in valid_vals:
            return 'unknown'
    if raw_has_http_or_href == 1 or raw_has_spaced_url == 1 or raw_has_bare_domain == 1 or raw_meta_url_flag == 1:
        return 'has_url_raw'
    if raw_has_placeholder == 1:
        return 'placeholder_present'
    if min(raw_has_http_or_href, raw_has_spaced_url, raw_has_bare_domain, raw_has_placeholder) < 0:
        return 'unknown'
    if str(motivation).strip().lower() == 'follow the link':
        return 'unknown'
    if raw_provenance_trust in ('raw_unmodified', 'detokenized_legacy'):
        return 'naturally_urlless'
    if raw_provenance_trust == 'preprocessed_corpus' and raw_meta_url_flag == 0:
        return 'naturally_urlless'
    return 'unknown'


def extract_16_features(text_str: str, subj_len: int | None = None, body_len: int | None = None, prefix: str = 'f_') -> dict:
    t_no_tok = STRIP_SPEC_RE.sub(' ', text_str or '')
    if subj_len is None or body_len is None:
        if ' | ' in t_no_tok:
            s_part, b_part = t_no_tok.split(' | ', 1)
        else:
            s_part, b_part = '', t_no_tok
        subj_len = len(s_part.strip())
        body_len = len(b_part.strip())
    words = WORD_RE.findall(t_no_tok)
    n_words = max(len(words), 1)
    n_chars = max(len(t_no_tok), 1)
    alpha_chars = len(re.findall(r'[A-Za-z]', t_no_tok))
    upper_chars = len(re.findall(r'[A-Z]', t_no_tok))
    digit_chars = len(re.findall(r'[0-9]', t_no_tok))
    return {
        f'{prefix}subj_len_log': math.log1p(subj_len),
        f'{prefix}body_len_log': math.log1p(body_len),
        f'{prefix}word_cnt_log': math.log1p(len(words)),
        f'{prefix}avg_word_len': sum(len(w) for w in words) / n_words,
        f'{prefix}upper_ratio': upper_chars / max(alpha_chars, 1),
        f'{prefix}digit_ratio': digit_chars / n_chars,
        f'{prefix}excl_log': math.log1p(t_no_tok.count('!')),
        f'{prefix}quest_log': math.log1p(t_no_tok.count('?')),
        f'{prefix}currency_cnt': float(len(CURRENCY_RE.findall(t_no_tok))),
        f'{prefix}pronoun_2nd_ratio': len(PRONOUN_2ND_RE.findall(t_no_tok)) / n_words,
        f'{prefix}pronoun_1st_pl_ratio': len(PRONOUN_1ST_PL_RE.findall(t_no_tok)) / n_words,
        f'{prefix}ttr': len(set(w.lower() for w in words)) / n_words,
        f'{prefix}cta_urgency': float(len(CTA_URGENCY_RE.findall(t_no_tok))),
        f'{prefix}cta_credential': float(len(CTA_CREDENTIAL_RE.findall(t_no_tok))),
        f'{prefix}cta_financial': float(len(CTA_FINANCIAL_RE.findall(t_no_tok))),
        f'{prefix}cta_attach_reply': float(len(CTA_ATTACH_REPLY_RE.findall(t_no_tok))),
    }


def clean_email_v2_5(
    subject_raw: str,
    body_raw: str,
    is_detok_source: bool = False,
    compute_features: bool = True,
    keep_pre_ent: bool = False,
) -> dict:
    s_full = '' if subject_raw is None else str(subject_raw)
    b_full = '' if body_raw is None else str(body_raw)

    # Compute ALL raw URL flags BEFORE 20k truncation & BEFORE HTML stripping; -1 means NOT SCANNED!
    if compute_features:
        comb_full = f'{s_full}\n{b_full}'
        low_full = comb_full.lower()
        raw_has_spaced_url = int(('http' in low_full or 'www' in low_full) and bool(SPACED_URL_DETECT_RE.search(comb_full)))
        raw_has_http_or_href = int(
            (('http' in low_full or 'www.' in low_full) and bool(URL_RE.search(comb_full))) or
            ('href' in low_full and bool(HREF_URL_RE.search(comb_full)))
        )
        raw_has_placeholder = int(('[' in comb_full or '<' in comb_full) and bool(LINK_SLOT_RE.search(comb_full)))
        if '.' in comb_full:
            comb_no_email_url = URL_RE.sub(' ', RAW_EMAIL_RE.sub(' ', comb_full))
            comb_no_email_url = REAL_HTML_RE.sub(' ', comb_no_email_url) if '<' in comb_no_email_url else comb_no_email_url
            raw_bare_dom_cnt = len(BARE_DOMAIN_RE.findall(comb_no_email_url))
        else:
            raw_bare_dom_cnt = 0
        raw_has_bare_domain = int(raw_bare_dom_cnt > 0)
        comb_rejoined = rejoin_spaced_urls(comb_full)
        low_rej = comb_rejoined.lower()
        raw_http_cnt = len(URL_RE.findall(comb_rejoined)) if ('http' in low_rej or 'www.' in low_rej) else 0
        raw_link_slot_cnt = len(LINK_SLOT_RE.findall(comb_full)) if raw_has_placeholder else 0
    else:
        raw_has_http_or_href = raw_has_spaced_url = raw_has_bare_domain = raw_has_placeholder = -1
        raw_http_cnt = raw_link_slot_cnt = raw_bare_dom_cnt = -1

    s_raw = s_full[:1000]
    b_raw = (b_full[:12000] + '\n' + b_full[-8000:]) if len(b_full) > 20000 else b_full
    combined_raw = f'{s_raw}\n{b_raw}'

    is_asc = combined_raw.isascii()
    zw_count = 0 if is_asc else len(ZERO_WIDTH_RE.findall(combined_raw))
    has_latin = bool(re.search(r'[A-Za-z]', combined_raw))
    homo_count = 0 if (is_asc or not has_latin) else len(HOMOGLYPH_CHARS_RE.findall(combined_raw))
    has_mojibake = 0 if is_asc else int(bool(MOJIBAKE_RE.search(combined_raw)))
    has_qp = int('=' in b_raw and bool(QP_RE.search(b_raw)))
    has_mime = int(('Content-' in b_raw or 'MIME' in b_raw or 'NextPart_' in b_raw) and bool(MIME_INLINE_RE.search(b_raw)))
    has_html = int('<' in b_raw and bool(REAL_HTML_RE.search(b_raw)))

    def _clean_part(txt: str, is_body: bool) -> tuple[str, str]:
        if not txt:
            return '', ''
        if not txt.isascii():
            txt = repair_mojibake(txt)
        if is_body:
            low_b = txt.lower()
            if 'content-' in low_b or 'mime' in low_b or 'nextpart_' in low_b or 'x-mailer' in low_b:
                txt = MIME_HEADER_LINE_RE.sub(' ', txt)
                txt = MIME_BOUNDARY_RE.sub(' ', txt)
                txt = MIME_INLINE_RE.sub(' ', txt)
            if '=' in txt and QP_RE.search(txt):
                try:
                    txt = quopri.decodestring(txt.encode('utf-8', errors='ignore')).decode('utf-8', errors='replace')
                except Exception:
                    pass
            if '<' in txt and REAL_HTML_RE.search(txt):
                txt = re.sub(r'<([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})>', r' \1 ', txt)
                try:
                    soup = BeautifulSoup(txt, 'html.parser')
                    for tag in soup(['script', 'style']):
                        tag.decompose()
                    txt = soup.get_text(' ')
                except Exception:
                    txt = REAL_HTML_RE.sub(' ', txt)
            if '&' in txt:
                txt = html_lib.unescape(txt)
            if 'ubject' in txt[:40] or 'UBJECT' in txt[:40]:
                txt = SUBJ_LEAK_RE.sub('', txt)
        else:
            if '&' in txt:
                txt = html_lib.unescape(txt)
            if '[' in txt:
                txt = MAILING_LIST_TAG_RE.sub(' ', txt)
            txt = REPLY_PREFIX_RE.sub('', txt)

        if '`' in txt:
            txt = MD_FENCE_RE.sub(' ', txt)
        if '**' in txt:
            txt = MD_BOLD_RE.sub(r'\1', txt)
        if '#' in txt:
            txt = MD_HEADER_RE.sub(' ', txt)

        if not txt.isascii():
            txt = ZERO_WIDTH_RE.sub('', txt)
            txt = unicodedata.normalize('NFKC', txt)
            if has_latin:
                txt = txt.translate(HOMOGLYPH_MAP)

        txt = rejoin_spaced_urls(txt)
        if is_detok_source:
            txt = DETOK_PUNCT_RE.sub(r'\1', txt)
            txt = DETOK_APOS_RE.sub(r"\1'\2", txt)
            txt = DETOK_HYPHEN_RE.sub(r'\1-\2', txt)
            txt = DETOK_PAREN_OPEN_RE.sub('(', txt)
            txt = DETOK_PAREN_CLOSE_RE.sub(')', txt)

        low_m2 = txt.lower()
        if 'content-' in low_m2 or 'mime' in low_m2 or 'nextpart_' in low_m2 or 'x-mailer' in low_m2:
            txt = MIME_INLINE_RE.sub(' ', txt)

        if '[' in txt or '<' in txt:
            txt = LINK_SLOT_RE.sub(' <URL> ', txt)
            txt = ENT_SLOT_RE.sub(' <ENT> ', txt)
            txt = MAILING_LIST_TAG_RE.sub(' ', txt)
        if '@' in txt:
            txt = RAW_EMAIL_RE.sub(' <EMAIL> ' if keep_pre_ent else ' <ENT> ', txt)
        low_t = txt.lower()
        if 'http' in low_t or 'www.' in low_t:
            txt = URL_RE.sub(' <URL> ', txt)
        if any(k in low_t for k in ('enron', 'monkey', 'jose', 'taint.org', 'untroubled', 'ceas-challenge', 'uwaterloo')):
            txt = HONEYPOT_SOURCE_RE.sub(' <ENT> ', txt)

        if keep_pre_ent:
            txt_pre = YEAR_RE.sub(' <YEAR> ', txt)
            txt_pre = MULTI_URL_RE.sub('<URL> ', txt_pre)
            txt_pre = MULTI_ENT_RE.sub('<ENT> ', txt_pre)
            txt_pre = WS_RE.sub(' ', txt_pre).strip()
            txt_can = COLLAPSE_PRE_ENT_RE.sub('<ENT>', txt_pre)
            txt_can = MULTI_ENT_RE.sub('<ENT> ', txt_can)
            txt_can = WS_RE.sub(' ', txt_can).strip()
            return txt_can, txt_pre
        else:
            txt = YEAR_RE.sub(' <ENT> ', txt)
            txt = MULTI_ENT_RE.sub('<ENT> ', txt)
            txt = MULTI_URL_RE.sub('<URL> ', txt)
            txt = WS_RE.sub(' ', txt).strip()
            return txt, ''

    subj_clean, subj_pre = _clean_part(s_raw, is_body=False)
    subj_clean = subj_clean[:500]
    body_clean_raw, body_pre_raw = _clean_part(b_raw, is_body=True)
    body_clean = head_tail_chars(body_clean_raw, 4000, 4000)

    text_canonical = f'{subj_clean} | {body_clean}'.strip() if subj_clean else body_clean
    text_url_dropped = WS_RE.sub(' ', URL_TOKEN_RE.sub(' ', text_canonical)).strip()

    if keep_pre_ent:
        subj_pre = subj_pre[:500]
        body_pre = head_tail_chars(body_pre_raw, 4000, 4000)
        text_pre_ent = f'{subj_pre} | {body_pre}'.strip() if subj_pre else body_pre
    else:
        text_pre_ent = ''

    if not compute_features:
        return {
            'text_canonical': text_canonical,
            'text_url_dropped': text_url_dropped,
            'text_pre_ent': text_pre_ent,
            'raw_has_http_or_href': -1,
            'raw_has_spaced_url': -1,
            'raw_has_bare_domain': -1,
            'raw_has_placeholder': -1,
        }

    text_url_count = text_canonical.count('<URL>')
    has_url_token_in_canonical = int(text_url_count > 0)
    feats = extract_16_features(text_url_dropped, len(subj_clean), len(body_clean), prefix='f_')
    return {
        'subject_clean': subj_clean,
        'body_clean': body_clean,
        'text_canonical': text_canonical,
        'text_url_dropped': text_url_dropped,
        'text_pre_ent': text_pre_ent,
        'text_url_count': text_url_count,
        'has_url_token_in_canonical': has_url_token_in_canonical,
        'raw_has_http_or_href': raw_has_http_or_href,
        'raw_has_spaced_url': raw_has_spaced_url,
        'raw_has_bare_domain': raw_has_bare_domain,
        'raw_has_placeholder': raw_has_placeholder,
        'raw_http_cnt': raw_http_cnt,
        'raw_link_slot_cnt': raw_link_slot_cnt,
        'raw_bare_dom_cnt': raw_bare_dom_cnt,
        'zero_width_count': zw_count,
        'homoglyph_count': homo_count,
        'has_mojibake_raw': has_mojibake,
        'has_qp_raw': has_qp,
        'has_mime_raw': has_mime,
        'has_html_raw': has_html,
        **feats,
    }


FEATURE_COLS = [
    'f_subj_len_log', 'f_body_len_log', 'f_word_cnt_log', 'f_avg_word_len',
    'f_upper_ratio', 'f_digit_ratio', 'f_excl_log', 'f_quest_log',
    'f_currency_cnt', 'f_pronoun_2nd_ratio', 'f_pronoun_1st_pl_ratio', 'f_ttr',
    'f_cta_urgency', 'f_cta_credential', 'f_cta_financial', 'f_cta_attach_reply',
]


def sha256_norm(txt: str, min_len: int = 1) -> str:
    norm = WS_RE.sub(' ', (txt or '').lower()).strip()
    if len(norm) < min_len:
        return ''
    return hashlib.sha256(norm.encode('utf-8', errors='ignore')).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def extract_domain(addr: str) -> str:
    if not isinstance(addr, str) or '@' not in addr:
        return ''
    m = re.search(r'@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', addr)
    return m.group(1).lower() if m else ''


def map_llm_family(source: str) -> str:
    s = str(source).lower()
    if 'gpt' in s:
        return 'OpenAI'
    if 'claude' in s:
        return 'Anthropic'
    if 'llama' in s:
        return 'Meta'
    if 'deepseek' in s:
        return 'DeepSeek'
    if 'mistral' in s:
        return 'Mistral'
    if 'qwen' in s:
        return 'Qwen'
    if 'phi' in s:
        return 'Phi'
    if 'grok' in s:
        return 'Grok'
    return 'Other_LLM'


def assign_neg_stratum(dataset: str, source: str, sub_corpus: str, label: int, label_3class: int) -> str:
    if label == 1:
        return 'positive'
    if dataset == 'phishfuzzer':
        return 'phishfuzzer_commercial_spam' if label_3class == 2 else 'phishfuzzer_valid'
    if dataset == 'anti_pluto_llm':
        return 'modern_bec_ham' if sub_corpus == 'modern_bec_2llm' else 'unseen_8llm_ham'
    if source == 'enron':
        return 'enron_ham'
    return 'non_enron_legacy_human_ham'


# Self-check conservative URL truth table on startup
assert derive_url_status_4way(0, 0, 0, 0, -1, 'unknown', '') == 'unknown', 'Unknown provenance must NOT be naturally_urlless!'
assert derive_url_status_4way(-1, -1, -1, -1, 0, 'raw_unmodified', '') == 'unknown', 'Unscanned (-1) must NOT be naturally_urlless!'
assert derive_url_status_4way(0, 0, 0, 0, -1, 'preprocessed_corpus', '') == 'unknown'
assert derive_url_status_4way(0, 0, 0, 0, 0, 'preprocessed_corpus', '') == 'naturally_urlless'
assert derive_url_status_4way(0, 0, 0, 0, -1, 'raw_unmodified', '') == 'naturally_urlless'
print('Sanitizer V2.5.1 ready | conservative URL truth table ASSERT PASS.')