"""Verifiable quotations behind a recall decision.

Every quotation is cut from the *currently active* row that was handed to
``query``.  Re-publishing or retiring a record therefore cannot leave an old
passage behind: the next decision rebuilds the explanation from whatever text
is active at that version.  A quotation stores the exact field path and the
half-open offsets inside the original field value, so a reviewer can replay
the slice and compare it character-for-character with ``quote``.
"""
from unicodedata import normalize as unicode_normalize

from ..model import ContractError, text
from .contracts import normalized

CHANNELS = ('title', 'tag', 'facet')


def folded(value):
    """Case/width-folded characters plus a map back to original offsets."""
    chars, mapping = [], []
    for index, char in enumerate(value):
        for piece in unicode_normalize('NFKC', char).casefold():
            chars.append(piece)
            mapping.append(index)
    return ''.join(chars), mapping


def overlap(value, needle):
    """Longest contiguous shared run; returns original offsets and verbatim text."""
    if not value or not needle:
        return None
    left, left_map = folded(value)
    right, _ = folded(needle)
    if not left or not right:
        return None
    previous = [0] * (len(right) + 1)
    best, end = 0, 0
    for row in range(1, len(left) + 1):
        current = [0] * (len(right) + 1)
        for column in range(1, len(right) + 1):
            if left[row - 1] == right[column - 1]:
                current[column] = previous[column - 1] + 1
                if current[column] > best:
                    best, end = current[column], row
        previous = current
    if not best:
        return None
    begin = left_map[end - best]
    stop = left_map[end - 1] + 1
    while begin < stop and value[begin].isspace():
        begin += 1
    while stop > begin and value[stop - 1].isspace():
        stop -= 1
    if begin >= stop:
        return None
    return begin, stop, value[begin:stop]


def resolve(row, path):
    """Walk a field path such as ``['title']``, ``['tags', 0]`` or ``['facets', 'class']``."""
    try:
        head = path[0]
        if head == 'facets':
            return row['facets'][path[1]]
        if head == 'tags':
            return row['tags'][path[1]]
        if head in ('title', 'body'):
            return row[head]
    except (KeyError, IndexError, TypeError):
        raise ContractError('STALE_EXPLANATION') from None
    raise ContractError('UNKNOWN_CITATION_FIELD')


def slice_passage(row, channel, keyword, declared):
    """Return ``(path, begin, end, quote)`` that supports one recall channel."""
    if channel == 'title':
        found = overlap(row['title'], keyword)
        if found is None:
            return None
        begin, stop, quote = found
        return ['title'], begin, stop, quote
    if channel == 'tag':
        best = None
        for index, tag in enumerate(row['tags']):
            found = overlap(tag, keyword)
            if found is not None and (best is None or found[1] - found[0] > best[1][1] - best[1][0]):
                best = (index, found)
        if best is None:
            return None
        index, (begin, stop, quote) = best
        return ['tags', index], begin, stop, quote
    if channel == 'facet':
        for dimension, label in row['facets'].items():
            if normalized(label) in declared:
                return ['facets', dimension], 0, len(label), label
        return None
    return None


def explain(key, row, ranks, keyword, declared, version):
    """Ordered quotations for one recalled row.

    The decisive channel is quoted first.  Only channels whose rank falls in
    the same corroboration band as that decisive hit are also quoted, so a
    weak match can float a record into the list but can never be promoted into
    the stated reason.  Channels outside the band remain in the recall result
    and its numeric ``channel_ranks`` evidence; they are simply not cited.
    """
    ordered = sorted((rank, CHANNELS.index(channel), channel)
                     for channel, rank in ranks.items() if channel in CHANNELS)
    if not ordered:
        return []
    horizon = max(4, ordered[0][0] + 2)
    passages = []
    for rank, position, channel in ordered:
        if rank > horizon:
            continue
        found = slice_passage(row, channel, keyword, declared)
        if found is None:
            continue
        path, begin, stop, quote = found
        passages.append({'type': 'passage', 'document': key, 'revision': row['revision'],
                         'version': version, 'channel': channel, 'rank': rank, 'path': path,
                         'begin': begin, 'end': stop, 'quote': quote,
                         'primary': not passages})
    return passages


def verify(row, passage):
    """Check one quotation against the active row; raise when it has gone stale."""
    if passage.get('revision') != row['revision']:
        raise ContractError('STALE_EXPLANATION')
    value = resolve(row, passage['path'])
    literal = text(passage.get('quote'), 'quote', 8000)
    if value[passage['begin']:passage['end']] != literal:
        raise ContractError('UNVERIFIED_QUOTE')
    return literal


def document_citation(row, path, begin, end):
    """Exact slice used by the citation route, validated against the active row."""
    target = resolve(row, path)
    if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= len(target):
        raise ContractError('INVALID_CITATION_RANGE')
    return target[begin:end]
