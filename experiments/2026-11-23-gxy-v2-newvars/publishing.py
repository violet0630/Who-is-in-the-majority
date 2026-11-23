"""One-off document conversion and publication with native Feishu equations."""

import json
import argparse
import hashlib
import os
import re
import shutil
import subprocess
from time import sleep
from html import escape
from pathlib import Path
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import mistune

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(__file__).with_name('publication.json')
REPORTS = {'v1': ROOT / 'docs/拓展实验方案与结果-v1.md', 'v2': ROOT / 'docs/拓展实验方案与结果.md'}
DOCUMENTS = {
    'v1': {'url': 'https://zcn275yyetuw.feishu.cn/docx/Ifeidw7zPoYi92xPLBKc9JSwnOj'},
    'v2': {'url': 'https://zcn275yyetuw.feishu.cn/docx/EHUsdAUZKoDRFSxpXPNcveMsnEV'},
}


def cli_command():
    executable = shutil.which('lark-cli')
    if not executable:
        raise RuntimeError('Official lark-cli executable is required')
    if os.name == 'nt' and Path(executable).suffix.lower() in ('.cmd', '.bat'):
        entry = Path(executable).parent/'node_modules/@larksuite/cli/scripts/run.js'
        node = shutil.which('node')
        if not node or not entry.is_file():
            raise RuntimeError('Official npm CLI Node launcher is required; shell wrappers are not used')
        return [node, str(entry)]
    return [executable]


def cli(*args):
    result = subprocess.run([*cli_command(), *args, '--as', 'user'], cwd=ROOT, capture_output=True)
    raw = result.stdout if result.returncode == 0 else result.stderr
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f'CLI exit {result.returncode}: {raw[:1200]!r}')
    if result.returncode != 0 or not data.get('ok'):
        raise RuntimeError(data)
    return data['data']


def call(*args):
    return cli('docs', *args)


def normalized_text(root):
    return re.sub(r'\s+', '', ''.join(root.itertext()))


class XmlReport:
    def __init__(self, path, urls):
        self.path = path
        self.urls = urls
        self.math = []
        self.images = 0
        self.image_paths = []

    def latex(self, match):
        formula = ' '.join((match.group(1) or match.group(2)).split())
        self.math.append(formula)
        return f'LATEXFORMULA{len(self.math) - 1}END'

    def inline(self, nodes):
        result = []
        for item in nodes:
            kind = item['type']
            raw = item.get('raw', '')
            if kind == 'text':
                chunks = re.split(r'(LATEXFORMULA\d+END)', raw)
                for chunk in chunks:
                    found = re.fullmatch(r'LATEXFORMULA(\d+)END', chunk)
                    result.append('<latex>' + escape(self.math[int(found[1])]) + '</latex>' if found else escape(chunk))
            elif kind == 'codespan':
                result.append('<span>' + escape(raw) + '</span>')
            elif kind in {'strong', 'emphasis'}:
                tag = 'b' if kind == 'strong' else 'em'
                result.append(f'<{tag}>' + self.inline(item['children']) + f'</{tag}>')
            elif kind in {'softbreak', 'linebreak'}:
                result.append('<br/>')
            elif kind == 'link':
                target = item['attrs']['url']
                if not re.match(r'https?://', target):
                    local = (self.path.parent / unquote(target)).resolve()
                    if local in REPORTS.values():
                        target = self.urls[next(key for key, value in REPORTS.items() if value == local)]
                    else:
                        raise ValueError(f'No published URL for local resource: {target}')
                result.append(f'<a href="{escape(target, quote=True)}">' + self.inline(item['children']) + '</a>')
            elif kind == 'image':
                file = (self.path.parent / unquote(item['attrs']['url'])).resolve()
                relative = file.relative_to(ROOT).as_posix()
                assert file.is_file(), file
                self.images += 1
                self.image_paths.append(file)
                result.append(f'<img path="@./{escape(relative, quote=True)}"/>')
            else:
                raise ValueError(f'Unsupported inline node: {item}')
        return ''.join(result)

    def block(self, nodes):
        parts = []
        for node in nodes:
            kind = node['type']
            if kind == 'blank_line':
                continue
            if kind == 'heading':
                level = node['attrs']['level']
                tag = 'title' if level == 1 else f'h{level - 1}'
                parts.append(f'<{tag}>' + self.inline(node['children']) + f'</{tag}>')
            elif kind in {'paragraph', 'block_text'}:
                children = node['children']
                if len(children) == 1 and children[0]['type'] == 'image':
                    parts.append(self.inline(children))
                else:
                    parts.append('<p>' + self.inline(children) + '</p>')
            elif kind == 'table':
                rows = []
                for section in node['children']:
                    if section['type'] == 'table_head':
                        cells = ['<th><p>' + self.inline(cell['children']) + '</p></th>' for cell in section['children']]
                        rows.append('<thead><tr>' + ''.join(cells) + '</tr></thead>')
                    elif section['type'] == 'table_body':
                        body = []
                        for row in section['children']:
                            body.append('<tr>' + ''.join('<td><p>' + self.inline(cell['children']) + '</p></td>' for cell in row['children']) + '</tr>')
                        rows.append('<tbody>' + ''.join(body) + '</tbody>')
                parts.append('<table>' + ''.join(rows) + '</table>')
            elif kind == 'list':
                tag = 'ol' if node['attrs']['ordered'] else 'ul'
                parts.append(f'<{tag}>' + ''.join('<li>' + self.block(item['children']) + '</li>' for item in node['children']) + f'</{tag}>')
            elif kind == 'block_code':
                lang = node.get('attrs', {}).get('info', '').split(' ')[0] or 'text'
                parts.append(f'<pre lang="{escape(lang, quote=True)}"><code>' + escape(node['raw']) + '</code></pre>')
            else:
                raise ValueError(f'Unsupported block node: {kind}')
        return ''.join(parts)

    def convert(self):
        text = self.path.read_text(encoding='utf-8')
        prepared = re.sub(r'\$\$(.*?)\$\$|(?<!\$)\$([^$\n]+)\$(?!\$)', self.latex, text, flags=re.S)
        ast = mistune.create_markdown(renderer='ast', plugins=['table'])(prepared)
        xml = self.block(ast)
        root = ET.fromstring('<root>' + xml + '</root>')
        assert len(root.findall('.//latex')) == len(self.math)
        assert len(root.findall('.//img')) == self.images
        assert root.find('title') is not None
        self.headings = [(node.tag, ''.join(node.itertext())) for node in root if re.fullmatch(r'h[1-9]',node.tag)]
        self.tables = len(root.findall('.//table'))
        self.expected_text = normalized_text(root)
        return xml


def verify_text(document, converter):
    root = ET.fromstring('<root>' + document['content'] + '</root>')
    formulas, pictures = root.findall('.//latex'), root.findall('.//img')
    assert len(pictures) == converter.images
    assert [' '.join((formula.text or '').split()) for formula in formulas] == converter.math
    assert 'LATEXFORMULA' not in document['content']
    headings = [(node.tag, ''.join(node.itertext())) for node in root if re.fullmatch(r'h[1-9]',node.tag)]
    assert headings == converter.headings
    assert len(root.findall('.//table')) == converter.tables
    assert normalized_text(root) == converter.expected_text
    return {'verified_revision': document['revision_id'],
            'verified_formulas': len(formulas), 'verified_images': len(pictures),
            'verified_headings': len(headings), 'verified_tables': converter.tables,
            'verified_text_sha256': hashlib.sha256(converter.expected_text.encode('utf-8')).hexdigest()}


def verify_document(document, converter, image_tokens=None):
    verified = verify_text(document, converter)
    root = ET.fromstring('<root>' + document['content'] + '</root>')
    tokens = image_tokens or {}
    assert all(image.get('src') or image.get('token') or tokens.get(image.get('id'))
               for image in root.findall('.//img'))
    return verified


def sync_images(document, converter, state, version, *, repair):
    """Attach checked local assets to existing blocks; persist only resource-ID hashes."""
    root = ET.fromstring('<root>' + document['content'] + '</root>')
    pictures = root.findall('.//img')
    assert len(pictures) == len(converter.image_paths)
    document_id = document['document_id']
    records = state[version].setdefault('image_sources', {})
    tokens = {}
    for number, (picture, path) in enumerate(zip(pictures, converter.image_paths), 1):
        block_id = picture.get('id')
        assert block_id, 'Full-detail image block ID required'
        endpoint = f'/open-apis/docx/v1/documents/{document_id}/blocks/{block_id}'
        block = cli('api', 'GET', endpoint)['block']
        token = block['image'].get('token')
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        asset_hash = hashlib.sha256(token.encode()).hexdigest() if token else None
        previous = records.get(block_id, {})
        if not token or previous.get('sha256') != source_hash or previous.get('asset_sha256') != asset_hash:
            if not repair:
                raise ValueError(f'Missing or unverified image asset: {path.name}')
            uploaded = call('+media-upload', '--parent-type', 'docx_image', '--parent-node', block_id,
                            '--doc-id', document_id, '--file', './' + path.relative_to(ROOT).as_posix())
            token = uploaded['file_token']
            cli('api', 'PATCH', endpoint, '--data', json.dumps({'replace_image': {'token': token}}))
            block = cli('api', 'GET', endpoint)['block']
            assert block['image']['token'] == token
        assert block['image']['width'] > 0 and block['image']['height'] > 0
        tokens[block_id] = token
        records[block_id] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': source_hash,
                             'asset_sha256': hashlib.sha256(token.encode()).hexdigest()}
        if repair:
            STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'media {number}/{len(pictures)} verified: {path.name}', flush=True)
        sleep(.35)
    state[version]['image_sources'] = {key: records[key] for key in tokens}
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions', nargs='+', choices=REPORTS, default=['v2'])
    parser.add_argument('--stage', choices=['convert', 'publish', 'verify'], default='convert')
    args = parser.parse_args()
    state = json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else json.loads(json.dumps(DOCUMENTS))
    for version in args.versions:
        if version not in state:
            raise ValueError(f'Existing document required for {version}; no new document created')
    urls = {key: value['url'] for key, value in state.items() if key in REPORTS}
    for version in args.versions:
        path = REPORTS[version]
        converter = XmlReport(path, urls)
        xml = converter.convert()
        target = Path(__file__).with_name(f'{version}-full-report.xml')
        if args.stage == 'convert':
            target.write_bytes(xml.encode('utf-8'))
            print(version, 'converted', len(converter.math), 'formulas', converter.images, 'images', flush=True)
            continue
        # Read the current structure before intentionally replacing the report.
        current = call('+fetch', '--doc', urls[version], '--detail', 'full')['document']
        if args.stage == 'verify':
            tokens = sync_images(current, converter, state, version, repair=False)
            verified = verify_document(current, converter, tokens)
            print(version, verified, flush=True)
            continue
        if version == 'v2':
            # The same independent audit gate protects statistics, report and publication.
            import importlib.util
            spec = importlib.util.spec_from_file_location('final_reporting', Path(__file__).with_name('reporting.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            catalog = module.complete_catalog()
            assert len(catalog) == 16
            count = len({r['run_path'] for d in catalog.values() for r in d['results']})
            assert f'{count}条完整15轮轨迹' in path.read_text(encoding='utf-8')
        target.write_bytes(xml.encode('utf-8'))
        digest = hashlib.sha256(xml.encode('utf-8')).hexdigest()
        try:
            verify_text(current, converter)
        except AssertionError:
            try:
                result = call('+update', '--doc', urls[version], '--command', 'overwrite', '--doc-format', 'xml',
                              '--revision-id', str(current['revision_id']),
                              '--content', '@./' + target.relative_to(ROOT).as_posix())
                assert result['result'] == 'success' and not result.get('warnings'), result
            except RuntimeError:
                # A server timeout can occur after the text was fully written.
                # Read back before retrying any mutation; exact text must match.
                current = call('+fetch', '--doc', urls[version], '--detail', 'full')['document']
                verify_text(current, converter)
            else:
                current = call('+fetch', '--doc', urls[version], '--detail', 'full')['document']
                verify_text(current, converter)
        state[version]['published'] = False
        tokens = sync_images(current, converter, state, version, repair=True)
        readback = call('+fetch', '--doc', urls[version], '--detail', 'full')['document']
        state[version].update(published=True, formulas=len(converter.math), images=converter.images,
                              revision_id=readback['revision_id'], warnings=[],
                              content_sha256=digest)
        state[version].update(verify_document(readback, converter, tokens))
        provenance = Path(__file__).with_name('provenance')
        provenance.mkdir(exist_ok=True)
        (provenance/f'{version}-publication-readback.json').write_text(
            json.dumps(readback, ensure_ascii=False, indent=2), encoding='utf-8')
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        print(version, 'published', {key:state[version][key] for key in ('revision_id','formulas','images','warnings')}, flush=True)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT))
    main()
