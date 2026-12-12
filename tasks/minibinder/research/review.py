"""Public, cited background for the persistent research session."""
from urllib.parse import urlsplit

from ldm_tts.harness import HarnessSubmissionError
from ldm_tts.harness.validation import field_errors


STATES = ('reviewed', 'no_sources', 'unavailable')
TEXT = {'type': 'string', 'minLength': 1, 'maxLength': 1024}
CLAIMS = {'type': 'array', 'maxItems': 12, 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['claim', 'source'],
    'properties': {'claim': TEXT, 'source': TEXT}}}
REVIEW = {'type': 'object', 'additionalProperties': False,
          'required': ['status', 'facts', 'data', 'hypotheses'],
          'properties': {'status': {'type': 'string', 'enum': list(STATES)},
                         'facts': CLAIMS, 'data': CLAIMS,
                         'hypotheses': {'type': 'array', 'maxItems': 12, 'items': TEXT}}}


def review_errors(review, web_enabled):
    errors = field_errors(review, REVIEW['required'], path='/review', label='Target review')
    if not isinstance(review, dict):
        return errors

    def check_text(text, path):
        if isinstance(text, str) and text.strip() and len(text) <= TEXT['maxLength']:
            return True
        errors.append(HarnessSubmissionError(path, 'review_text', 'Expected nonblank text.',
                                             'Supply a string of 1–1024 characters.'))
        return False

    for key in ('facts', 'data', 'hypotheses'):
        items = review.get(key, [])
        if not isinstance(items, list) or len(items) > REVIEW['properties'][key]['maxItems']:
            errors.append(HarnessSubmissionError('/review/'+key, 'review_list', 'Invalid review list.',
                                                 'Provide up to 12 entries, or [] if none.'))
            continue
        for i, item in enumerate(items):
            path = f'/review/{key}/{i}'
            if key == 'hypotheses':
                check_text(item, path)
                continue
            errors.extend(field_errors(item, ('claim', 'source'), path=path, label=f'{key} item {i+1}'))
            if not isinstance(item, dict):
                continue
            if 'claim' in item:
                check_text(item['claim'], path+'/claim')
            if 'source' in item and check_text(item['source'], path+'/source'):
                try:
                    url = urlsplit(item['source'])
                    if url.scheme in ('http', 'https') and url.hostname and not url.username:
                        continue
                except ValueError:
                    pass
                errors.append(HarnessSubmissionError(path+'/source', 'review_source',
                    f'{key} item {i+1} needs a source URL.', 'Use the publication or database URL.'))
    has_sources = bool(review.get('facts') or review.get('data'))
    status = review.get('status')
    if (status not in STATES or (status == 'reviewed') != has_sources
            or (web_enabled is False and status != 'unavailable')):
        errors.append(HarnessSubmissionError('/review/status', 'review_status',
            'Review status does not match the available evidence.',
            'Use reviewed for cited evidence, no_sources for an empty search, unavailable for no access.'))
    return errors
