#!/usr/bin/env python3
"""Split UTF-8 reports on line boundaries and verify byte-exact archives."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

MAX_PART = 200000
MAX_MAIN = 40000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split_lines(data, limit=MAX_PART):
    data.decode('utf-8')
    chunks, current = [], bytearray()
    for line in data.splitlines(keepends=True):
        if len(line) > limit:
            raise ValueError('单行超过分卷上限，停止以免破坏原文')
        if current and len(current) + len(line) > limit:
            chunks.append(bytes(current))
            current.clear()
        current.extend(line)
    if current:
        chunks.append(bytes(current))
    return chunks


def write_parts(directory, stem, data):
    paths = []
    for number, chunk in enumerate(split_lines(data), 1):
        path = directory / ('{}_{:03d}.md'.format(stem, number))
        with path.open('xb') as stream:
            stream.write(chunk)
        paths.append(path)
    return paths


def verify_archive(directory):
    manifest = json.loads((directory / 'index.json').read_text(encoding='utf-8'))
    whole = hashlib.sha256()
    count = 0
    for item in manifest['parts']:
        data = (directory / item['file']).read_bytes()
        if len(data) != item['bytes'] or digest(data) != item['sha256'] or len(data) > MAX_PART:
            raise ValueError('分卷校验失败: ' + item['file'])
        data.decode('utf-8')
        whole.update(data)
        count += len(data)
    if whole.hexdigest() != manifest['original_sha256'] or count != manifest['original_bytes']:
        raise ValueError('原文重建校验失败')
    return manifest


def archive(path, expected, mode):
    path = path.absolute()
    original = path.read_bytes()
    if digest(original) != expected:
        raise ValueError('原文件 SHA 已变化，停止')
    text = original.decode('utf-8')
    directory = path.parent / (path.stem + '_原文分卷_20261108')
    directory.mkdir(exist_ok=False)
    if mode == 'checkpoint':
        groups = [('历史', original)]
    else:
        large = re.search(r'^## [六七]、逐(?:扫描|场景)', text, re.M)
        classes = re.search(r'^## [七八]、逐类', text, re.M)
        ending = re.search(r'^## [八九]、(?:封存索引|范围与最终判断|最终判断)', text, re.M)
        if not (large and classes and ending and large.start() < classes.start() < ending.start()):
            raise ValueError('无法识别报告章节，停止')
        pre, detail, cls, post = text[:large.start()], text[large.start():classes.start()], text[classes.start():ending.start()], text[ending.start():]
        markers = list(re.finditer(r'^### .*$', detail, re.M))
        if len(markers) != 4:
            raise ValueError('逐扫描章节数量异常')
        groups = [('概要', pre.encode('utf-8')), ('说明', detail[:markers[0].start()].encode('utf-8'))]
        for i, marker in enumerate(markers):
            segment = detail[marker.start():markers[i + 1].start() if i + 1 < len(markers) else len(detail)]
            category = '留一扫描' if '留一' in marker.group() else '逐扫描'
            groups.append((category, segment.encode('utf-8')))
        groups.extend([('逐类', cls.encode('utf-8')), ('结尾', post.encode('utf-8'))])
    items = []
    for category, data in groups:
        for chunk in split_lines(data):
            name = 'part_{:03d}.md'.format(len(items) + 1)
            with (directory / name).open('xb') as stream:
                stream.write(chunk)
            items.append(dict(file=name, category=category, bytes=len(chunk), sha256=digest(chunk)))
    index = dict(original_name=path.name, original_bytes=len(original), original_sha256=expected, parts=items)
    with (directory / 'index.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(index, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    verify_archive(directory)
    if path.read_bytes() != original:
        raise ValueError('归档期间原文件变化，停止替换')
    links = lambda category: '、'.join('[{}]({}/{})'.format(x['file'], directory.name, x['file'])
                                      for x in items if x['category'] == category)
    if mode == 'checkpoint':
        start = original.find(b'\n## ', max(0, len(original) - 30000))
        if start < 0:
            raise ValueError('未找到最近状态章节边界')
        recent = original[start + 1:].decode('utf-8')
        main = ('# 研究执行检查点：当前入口\n\n'
                '## 当前操作边界（2026-11-08）\n\n'
                '- 最终研究接受标准为 HM 提升；Base IoU 和点准确率如实报告。历史 Base 保护门判定保持原样，不将失败改成通过。\n'
                '- 已获授权物理 GPU 1 和 7；regis4 已在 GPU7 运行，最近记录的 7/236 是既有观测，不代表实时状态。GPU1 的 gpu1_v1 运行器仍在实现，regis5 尚无真实 GPU 任务，待 GPU1 接入。\n'
                '- [GPU1 接入与双卡并行执行补充记录](GPU1接入与双卡并行执行补充记录_20261108.md)，SHA-256 `de81f112fbfe7acb0769d1e2444c384e509c673535096a6cf95dacba06f0ad99`。\n'
                '- regis4/5 按冻结规则手动推进；先平均各注册两推理 RNG，再跨注册等权汇总，不依据查询成绩挑分支。\n'
                '- 不改运行中的代码、helper、protocol、manifest、ledger、plan 或 artifacts；不读取原始 GT，不触碰第一工作。\n'
                '- Markdown 按 UTF-8 实际字节控制在 240,000 字节以内，建议分卷不超过 200,000 字节。\n\n'
                '## 完整历史与复原\n\n'
                '原文件按原字节顺序保存在 {}；[JSON 索引]({}/index.json)含原始 SHA-256、分卷顺序和各卷 SHA-256。'
                '依索引顺序拼接原文分卷即可复原原文件。下方为最近约 30 KB 的历史状态快照，旧的运行状态不等于当前实时状态。\n\n'
                .format(links('历史'), directory.name) + recent + '\n## 后续追加位置\n\n在此标题下按时间追加新的状态与操作边界；接近 240,000 字节前再次归档。\n')
    else:
        index_links = '\n'.join('- {}：{}'.format(category, links(category)) for category in ('逐扫描', '留一扫描', '逐类'))
        main = (pre + '\n## 明细分卷及原文复原\n\n' + index_links + '\n\n'
                '所有原始字节（含概要、说明与结尾）按顺序保存在原文分卷；'
                '[JSON 索引]({}/index.json)记录原始 SHA-256、分卷顺序和各卷 SHA-256，可按顺序拼接复原。\n\n'
                .format(directory.name) + post)
    encoded = main.encode('utf-8')
    if len(encoded) > MAX_MAIN:
        raise ValueError('主入口超过建议大小，未替换')
    temporary = path.with_name(path.name + '.preview_tmp_20261108')
    with temporary.open('xb') as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    if path.read_bytes() != original:
        raise ValueError('替换前原文件变化，停止')
    verify_archive(directory)
    os.replace(temporary, path)
    return dict(path=str(path), main_bytes=len(encoded), archive=str(directory), original_sha256=expected,
                parts=[dict(file=x['file'], category=x['category'], bytes=x['bytes']) for x in items])


def present_report(report, out):
    """Write a summary and separate detailed sections into a fresh child directory."""
    large = report.index('## 六、逐扫描与留一扫描\n')
    classes = report.index('## 七、逐类累计\n', large)
    ending = report.index('## 八、封存索引\n', classes)
    prefix, detail, cls, suffix = report[:large], report[large:classes], report[classes:ending], report[ending:]
    markers = list(re.finditer(r'^### RNG \d+：(?:逐扫描|留一扫描)$', detail, re.M))
    if len(markers) != 4:
        raise ValueError('报告明细章节数量异常')
    description = detail[:markers[0].start()]
    grouped = {'per_scene': [], 'leave_one': []}
    for i, marker in enumerate(markers):
        section = detail[marker.start():markers[i + 1].start() if i + 1 < len(markers) else len(detail)]
        grouped['leave_one' if '留一扫描' in marker.group() else 'per_scene'].append(section)
    directory = out / '报告明细'
    directory.mkdir(exist_ok=False)
    links = []
    for stem, label, data in (('per_scene', '逐扫描', description + ''.join(grouped['per_scene'])),
                              ('leave_one', '留一扫描', description + ''.join(grouped['leave_one'])),
                              ('per_class', '逐类累计', cls)):
        paths = write_parts(directory, stem, data.encode('utf-8'))
        links.append('- {}：{}'.format(label, '、'.join('[{}](报告明细/{})'.format(p.name, p.name) for p in paths)))
    main = prefix + '## 明细分卷\n\n' + '\n'.join(links) + '\n\n' + suffix
    encoded = main.encode('utf-8')
    if len(encoded) > MAX_PART:
        raise ValueError('主报告超过分卷上限')
    with (out / '中文实验报告.md').open('xb') as stream:
        stream.write(encoded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('mode', choices=('checkpoint', 'report'))
    args = parser.parse_args()
    print(json.dumps(archive(args.path, args.sha256, args.mode), ensure_ascii=False, indent=2))
