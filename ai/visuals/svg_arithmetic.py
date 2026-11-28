"""Evaluate authored coordinate bindings without adding shapes, colors or calls."""
import ast
import json
import math
import re
from xml.etree import ElementTree as ET


def calculate(expression, names, reference=None):
    if not isinstance(expression, str) or len(expression) > 500:
        raise ValueError('invalid arithmetic expression')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError('arithmetic expression too large')
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.Name) and node.id in names:
            value = names[node.id]
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and reference is not None):
            # This is an SVG ID/coordinate lookup, never Python attribute access.
            value = reference(node.value.id, node.attr)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): value = a+b
            elif isinstance(node.op, ast.Sub): value = a-b
            elif isinstance(node.op, ast.Mult): value = a*b
            else: value = a/b
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {'sin': 1, 'cos': 1, 'sqrt': 1, 'atan2': 2, 'hypot': 2}
              and len(node.args) == {'sin': 1, 'cos': 1, 'sqrt': 1, 'atan2': 2, 'hypot': 2}[node.func.id]
              and not node.keywords):
            value = getattr(math, node.func.id)(*(visit(arg) for arg in node.args))
        else:
            raise ValueError('unsupported arithmetic syntax')
        if not math.isfinite(value) or abs(value) > 1e9:
            raise ValueError('nonfinite or excessive arithmetic result')
        return value
    return visit(tree.body)


def _constrain_variables(raw, definitions, initial, reference):
    """Solve authored segment relations, never infer a topic or create shapes.

    Points name existing arithmetic variables. Dependent SVG coordinates are
    evaluated afterwards, so polygons, guides and markers keep shared vertices.
    """
    constraints = json.loads(raw)
    if not isinstance(constraints, list) or len(constraints) > 16:
        raise ValueError('invalid arithmetic constraints')
    known = {key for key, _ in definitions}
    overrides = {}
    reference_keys = set()
    for spec in constraints:
        if not isinstance(spec, dict) or set(spec) - {'kind', 'baseline', 'segment', 'length_ratio'}:
            raise ValueError('unsupported arithmetic constraint')
        if spec.get('kind') != 'perpendicular':
            raise ValueError('unsupported segment relation')
        def point(keys):
            if (not isinstance(keys, list) or len(keys) != 2
                    or any(not isinstance(k, str) or k not in known for k in keys)):
                raise ValueError('constraint points must name existing variables')
            return tuple(initial[k] for k in keys)
        baseline, segment = spec.get('baseline'), spec.get('segment')
        if not all(isinstance(p, list) and len(p) == 2 for p in (baseline, segment)):
            raise ValueError('constraint requires two endpoints per segment')
        a, b = map(point, baseline)
        reference_keys.update(baseline[0] + baseline[1])
        p, f = map(point, segment)
        targets = segment[0] + segment[1]
        if set(targets) & overrides.keys():
            raise ValueError('conflicting constraint variables')
        if set(segment[0]) & set(baseline[0] + baseline[1]):
            raise ValueError('moving point cannot own the reference baseline')
        dx, dy = b[0] - a[0], b[1] - a[1]
        size = math.hypot(dx, dy)
        if size <= 1e-9:
            raise ValueError('zero reference segment')
        ux, uy = dx / size, dy / size
        along = (f[0] - a[0]) * ux + (f[1] - a[1]) * uy
        foot = (a[0] + along * ux, a[1] + along * uy)
        side = ux * (p[1] - foot[1]) - uy * (p[0] - foot[0])
        if abs(side) <= 1e-9:
            raise ValueError('perpendicular side is ambiguous')
        distance = math.hypot(p[0] - f[0], p[1] - f[1])
        if 'length_ratio' in spec:
            ratio = calculate(str(spec['length_ratio']), initial, reference)
            if ratio <= 0:
                raise ValueError('nonpositive length ratio')
            distance = size * ratio
        sign = 1 if side > 0 else -1
        moved = (foot[0] - sign * uy * distance, foot[1] + sign * ux * distance)
        values = (*moved, *foot)
        if any(not math.isfinite(v) or abs(v) > 1e9 for v in values):
            raise ValueError('excessive constrained coordinate')
        planned = {}
        for key, value in zip(targets, values):
            if key in planned and not math.isclose(value, planned[key], rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError('coupled coordinates require independent variables')
            planned[key] = value
        for key, value in planned.items():
            if key in baseline[0] + baseline[1] and not math.isclose(value, initial[key], abs_tol=1e-9):
                raise ValueError('constraint would change its reference segment')
            overrides[key] = value
    if any(k in overrides and not math.isclose(overrides[k], initial[k], abs_tol=1e-9)
           for k in reference_keys):
        raise ValueError('interdependent constraint baselines')
    # Re-evaluate dependencies after the simultaneous coordinate correction.
    names = {'pi': math.pi, 'tau': math.tau}
    for key, expression in definitions:
        names[key] = overrides[key] if key in overrides else calculate(expression, names, reference)
    if any(not math.isclose(names[k], initial[k], rel_tol=1e-12, abs_tol=1e-9)
           for k in reference_keys):
        raise ValueError('reference segment depends on moved variables')
    for spec in constraints:
        if 'length_ratio' in spec and not math.isclose(
                calculate(str(spec['length_ratio']), names, reference),
                calculate(str(spec['length_ratio']), initial, reference),
                rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('length ratio depends on moved variables')
    return names, len(constraints)


def apply_arithmetic(svg, *, target_ids=None):
    """Resolve one atomic set of coordinate bindings; retain all other attributes."""
    if 'data-math-' not in svg:
        return svg, []
    try:
        root = ET.fromstring(svg)
        names = {'pi': math.pi, 'tau': math.tau}
        numeric = {'x','y','x1','x2','y1','y2','cx','cy','r','rx','ry','width','height','dx','dy'}
        ids = {}
        parents = {id(e): p for p in root.iter() for e in p}
        for el in root.iter():
            if el.get('id'):
                ids.setdefault(el.get('id'), []).append(el)
        cache, pending = {}, set()
        def coordinate(el, attribute):
            key = (id(el), attribute)
            if key in cache: return cache[key]
            if key in pending or len(pending) >= 100 or len(cache) >= 2000:
                raise ValueError('cyclic or excessive coordinate references')
            pending.add(key)
            try:
                expression = el.get('data-math-' + attribute)
                value = (calculate(expression, names, reference) if expression is not None
                         else float(el.get(attribute)))
                if not math.isfinite(value) or abs(value) > 1e9:
                    raise ValueError('invalid referenced coordinate')
                cache[key] = value
                return value
            finally:
                pending.remove(key)
        def reference(identifier, attribute):
            matches = ids.get(identifier, [])
            vertex = re.fullmatch(r'([xy])(\d+)', attribute)
            polygon = len(matches)==1 and matches[0].tag.rsplit('}',1)[-1] in {'polygon','polyline','path'}
            if len(matches) != 1 or (attribute not in numeric and not (polygon and vertex)):
                raise ValueError('unknown or ambiguous SVG coordinate')
            el = matches[0]
            ancestor = el
            while ancestor is not None:
                if ancestor.get('transform'):
                    raise ValueError('coordinate reference has a transformed frame')
                ancestor = parents.get(id(ancestor))
            if polygon and vertex:
                if el.tag.rsplit('}',1)[-1]=='path':
                    from ai.visuals.geometry_handoff import shape_vertices
                    points=shape_vertices(el);index=int(vertex[2])
                    if index>=len(points):raise ValueError('unknown path vertex')
                    return points[index][vertex[1]=='y']
                raw=el.get('points','')
                bound=el.get('data-math-points')
                if bound:
                    key=(id(el),'points')
                    if key in pending:raise ValueError('cyclic polygon reference')
                    pending.add(key)
                    try:
                        raw=re.sub(r'\{([^{}]+)\}',lambda m:str(calculate(m[1],names,reference)),bound)
                    finally:pending.remove(key)
                values=[float(v) for v in raw.replace(',',' ').split()]
                index=2*int(vertex[2])+(vertex[1]=='y')
                if len(values)%2 or index>=len(values):raise ValueError('unknown polygon vertex')
                return values[index]
            return coordinate(el, attribute)
        definitions = root.get('data-math-vars', '')
        if len(definitions) > 12000:
            raise ValueError('too many variables')
        declared = []
        for definition in definitions.split(';'):
            if not definition.strip(): continue
            key, expression = definition.split('=', 1)
            key = key.strip()
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', key) or key in names:
                raise ValueError('invalid or duplicate variable')
            names[key] = calculate(expression.strip(), names, reference)
            declared.append((key, expression.strip()))
        constraint_count = 0
        constraint_diagnostics = []
        if root.get('data-math-constraints'):
            # Reject ambiguous dependencies rather than using coordinates cached
            # before a constrained variable changed. Variables may still refer to
            # other variables; SVG ID references remain supported in attributes.
            try:
                if any(isinstance(n, ast.Attribute) for _, expression in declared
                       for n in ast.walk(ast.parse(expression, mode='eval'))):
                    raise ValueError('constraint variables cannot depend on SVG attributes')
                constrained, constraint_count = _constrain_variables(
                    root.get('data-math-constraints'), declared, names, reference)
                names = constrained
            except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as exc:
                # Optional relation metadata must not disable valid pre-existing
                # arithmetic. Apply none of a conflicting relation's changes.
                constraint_diagnostics.append({'kind':'segment_constraints', 'status':'skipped', 'reason':str(exc)})
            cache.clear()
        changes = []
        for el in root.iter():
            if target_ids is not None and el.get("id") not in target_ids:
                continue
            for key, expression in el.attrib.items():
                if not key.startswith('data-math-') or key in {'data-math-vars', 'data-math-constraints'}: continue
                attribute = key[len('data-math-'):]
                # Non-coordinate annotations are metadata, not failed geometry.
                # Attribute ownership is defined by this vocabulary, never by
                # an unrestricted shared prefix such as data-math-title.
                if attribute not in numeric | {'d', 'points', 'transform'}:
                    continue
                if attribute in numeric:
                    value = coordinate(el, attribute)
                    if attribute in {'r','rx','ry','width','height'} and value < 0:
                        raise ValueError('negative extent')
                    replacement = f'{value:.12g}'
                elif attribute in {'d','points','transform'}:
                    if len(expression) > 12000: raise ValueError('path too long')
                    replacement = re.sub(r'\{([^{}]+)\}', lambda m: f'{calculate(m[1], names, reference):.12g}', expression)
                    if attribute == 'transform':
                        # Native SVG transforms reuse authored geometry; no scene
                        # or topic-specific shape is constructed by the evaluator.
                        pattern = r'(translate|rotate|scale|matrix)\s*\(([^()]*)\)'
                        matches = list(re.finditer(pattern, replacement))
                        if not matches or re.sub(pattern, '', replacement).strip(' ,\t\r\n'):
                            raise ValueError('unsupported bound transform')
                        for match in matches:
                            values = match[2].replace(',', ' ').split()
                            allowed = {'translate': (1,2), 'rotate': (1,3), 'scale': (1,2), 'matrix': (6,)}
                            if len(values) not in allowed[match[1]] or any(not math.isfinite(float(v)) for v in values):
                                raise ValueError('invalid bound transform')
                    elif re.search(r'[^MLHVCSQTAZmlhvcsqtaz0-9eE+.,\s-]', replacement):
                        raise ValueError('invalid bound path')
                else:
                    raise ValueError('non-geometric binding')
                if el.tag.rsplit('}',1)[-1] == 'line' and attribute in {'x','y'}:
                    # A line has endpoint coordinates, not a rendered x/y.
                    # Accept an unambiguous shared-coordinate binding only;
                    # never flatten a sloping segment or override explicit ends.
                    ends=[attribute+'1',attribute+'2']
                    if (any(el.get('data-math-'+end) is not None for end in ends)
                            or abs(float(el.get(ends[0]))-float(el.get(ends[1])))>1e-9):
                        raise ValueError('ambiguous line coordinate binding')
                    for end in ends:
                        if el.get(end)!=replacement:changes.append((el,end,replacement))
                    continue
                if el.get(attribute) != replacement:
                    changes.append((el, attribute, replacement))
        if len(changes) > 2000: raise ValueError('too many bindings')
        for el, attribute, replacement in changes: el.set(attribute, replacement)
        ET.register_namespace('', 'http://www.w3.org/2000/svg')
        return ET.tostring(root, encoding='unicode'), [{'kind':'arithmetic_bindings', 'status':'applied', 'attributes':len(changes), 'constraints':constraint_count}, *constraint_diagnostics]
    except (ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, ET.ParseError) as exc:
        return svg, [{'kind':'arithmetic_bindings', 'status':'skipped', 'reason':str(exc)}]
