"""AMQ-Bench scoring uses the standard library and makes no model or service calls."""
from collections import Counter
from itertools import combinations
import re
RETURN_MARKERS = {'return', 'output', 'result', 'produce', 'generate', 'respond', 'yield'}
CONSTRAINT_KEYS = {'enum', 'default', 'format', 'pattern', 'minimum', 'maximum'}
VERIFIED = {'verify_script', 'verify_script+llm_verify'}

def parse_docstring_params(docstring):
    """Historical Google-style Args parser; unmodified matching behavior."""
    result = {}
    if not docstring:
        return result
    current_param, current_desc, in_args = None, [], False
    for line in docstring.split('\n'):
        stripped = line.strip()
        if re.match(r'^(Args|Arguments|Parameters|Params)\s*:', stripped):
            in_args = True
            continue
        if re.match(r'^(Returns?|Raises?|Yields?|Notes?|Examples?|Attributes?)\s*:', stripped):
            in_args = False
            if current_param:
                result[current_param] = ' '.join(current_desc).strip()
                current_param, current_desc = None, []
            continue
        if in_args:
            match = re.match(r'(\w+)\s*(?:\(.*?\))?\s*:\s*(.*)', stripped)
            if match:
                if current_param:
                    result[current_param] = ' '.join(current_desc).strip()
                current_param = match.group(1)
                current_desc = [match.group(2)] if match.group(2) else []
            elif current_param and stripped:
                current_desc.append(stripped)
    if current_param:
        result[current_param] = ' '.join(current_desc).strip()
    return result


def interface_observations(record):
    """Recover unrounded observations from stored schemas and probe outcomes."""
    tools, probes = record['d2_tool_schemas'], record['gov_probe_details']
    assert tools and len(tools) == len(probes)
    descriptions = [t.get('description') or '' for t in tools]
    nonempty = [d for d in descriptions if d.strip()]
    coverage = len(nonempty) / len(tools)
    avg_words = sum(len(d.split()) for d in nonempty) / len(nonempty) if nonempty else 0.0
    length = min(avg_words / 25.0, 1.0)
    lexical = 1.0
    for left, right in combinations([set(d.lower().split()) for d in nonempty], 2):
        union = len(left | right)
        distance = 1.0 - (len(left & right) / union if union else 1.0)
        lexical = min(lexical, distance)
    c = Counter(tools=len(tools), tool_described=len(nonempty), parameters=0,
                parameter_documented=0, parameter_schema_documented=0,
                parameter_constraint_field=0, parameter_type=0, parameter_required_clear=0,
                parameter_validation_field=0, parameter_default=0)
    for tool in tools:
        schema = tool.get('inputSchema') or {}
        docs = parse_docstring_params(tool.get('description') or '')
        for name, param in schema.get('properties', {}).items():
            desc = param.get('description', '')
            schema_desc = bool(desc.strip())
            if not desc.strip():
                desc = docs.get(name, '')
            c.update(parameters=1, parameter_documented=bool(desc.strip()),
                     parameter_schema_documented=schema_desc,
                     parameter_constraint_field=bool(CONSTRAINT_KEYS.intersection(param)),
                     parameter_type=bool(param.get('type', '')),
                     parameter_required_clear='required' in schema,
                     parameter_validation_field=bool((CONSTRAINT_KEYS-{'default'}).intersection(param)),
                     parameter_default='default' in param)
    def param_ratio(key):
        return c[key] / c['parameters'] if c['parameters'] else 0.0
    param_desc = param_ratio('parameter_documented')
    constraints = param_ratio('parameter_constraint_field')
    return_count = sum(any(w in d.lower() for w in RETURN_MARKERS) for d in descriptions)
    valid_count = len(probes)
    structured_count = sum(p.get('structured') is True for p in probes)
    invalid_probes = [p for p in probes if 'error_handled' in p]
    invalid_count = len(invalid_probes)
    error_count = sum(p['error_handled'] is True for p in invalid_probes)
    # error_specific in details is not itself gated; the historical score is.
    specific_count = sum(p['error_handled'] is True and p.get('error_specific') is True
                         for p in invalid_probes)
    return_rate = return_count / len(tools)
    json_rate = structured_count / valid_count if valid_count else 0.0
    error_rate = error_count / invalid_count if invalid_count else 0.0
    specific_rate = specific_count / invalid_count if invalid_count else 0.0
    return dict(d=coverage, l=length, x=lexical, p=param_desc, c=constraints,
                r=return_rate, j=json_rate, e=error_rate, s=specific_rate)


def score_record(record):
    """Return A, U, V, Q (0–1) and components; U is undefined when A=0.

    A uses the saved Docker-build and MCP-health outcomes. All outcomes without
    successful task verification receive V=0, following the final adjudication.
    Raw legacy scores and labels remain untouched.
    """
    a = int(bool(record['d1_build_success'] and record.get('d1_service_health', False)))
    v = int(a and record.get('d3_method') in VERIFIED and bool(record.get('d3_pass')))
    result = dict(A=a, U=None, V=v, Q=0.0, TSS=None, ACS=None, RI=None, EFQ=None)
    if a:
        z = interface_observations(record)
        parts = dict(TSS=(z['d']+z['l']+z['x'])/3, ACS=(z['p']+z['c'])/2,
                     RI=(z['r']+z['j'])/2, EFQ=(z['e']+z['s'])/2)
        u = sum(parts.values())/4
        result.update(U=u, Q=(u+v)/2, **parts, **z)
    return result
