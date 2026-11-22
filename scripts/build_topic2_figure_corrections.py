"""Build figure-only corrections found during the 22-activity visual review.

No database writes. Source crop coordinates use the inspected 694 x 900 page.
"""
import base64
import io
import math
from pathlib import Path


def source_crop(pdf, page, box):
    p = pdf[page + 7]
    w, h = p.get_width(), p.get_height()
    x0, y0, x1, y1 = box
    im = p.render(scale=2.2, crop=(x0 / 694 * w, (900-y1) / 900 * h,
                                  (694-x1) / 694 * w, y0 / 900 * h),
                  draw_annots=False).to_pil()
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    iw, ih = im.size
    pad = 18
    data = base64.b64encode(buf.getvalue()).decode()
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {iw+2*pad} {ih+2*pad}" role="img">'
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<image x="{pad}" y="{pad}" width="{iw}" height="{ih}" '
            f'href="data:image/png;base64,{data}"/></svg>')


def angle_investigation():
    # Draw the supplied angles faithfully without labelling either answer.
    body = '<rect width="760" height="360" fill="white"/>'
    for x, left, right in [(45, 50, 40), (420, 25, 43)]:
        a, b = math.radians(left), math.radians(right)
        length = 280
        dx = length * math.tan(b) / (math.tan(a) + math.tan(b))
        height = dx * math.tan(a)
        pts = [(x, 255), (x+length, 255), (x+dx, 255-height)]
        # Verify actual polygon angles, independently of its labels.
        for i, expected in [(0, left), (1, right)]:
            p, q, r = pts[i], pts[(i+1) % 3], pts[(i+2) % 3]
            u = (q[0]-p[0], q[1]-p[1]); v = (r[0]-p[0], r[1]-p[1])
            actual = math.degrees(math.acos(sum(a*b for a, b in zip(u, v)) /
                                           (math.hypot(*u)*math.hypot(*v))))
            assert abs(actual-expected) < 1e-8
        body += ('<polygon points="'+' '.join(f'{px:.4f},{py:.4f}' for px, py in pts)
                 +'" fill="#e4effa" stroke="#225d98" stroke-width="2.5"/>')
        for tx, ty, label in [(x+12, 309, f'{left}°'), (x+length-12, 309, f'{right}°'),
                               (x+dx, 255-height-22, '?')]:
            body += (f'<text x="{tx:.4f}" y="{ty:.4f}" text-anchor="middle" '
                     f'font-family="Arial" font-size="23" fill="#243a4a">{label}</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 360" role="img">'+body+'</svg>'


def build(pdf):
    return {
        'G6.M1.T2.VISUAL.L2.TTT': source_crop(pdf, 114, (208, 180, 518, 344)),
        'G6.M1.T2.VISUAL.L3.A3_3': source_crop(pdf, 125, (83, 609, 519, 783)),
        'G6.M1.T2.VISUAL.L2.A2_1': angle_investigation(),
    }


if __name__ == '__main__':
    import argparse
    import pypdfium2
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-pdf', type=Path, required=True)
    args = parser.parse_args()
    rows = build(pypdfium2.PdfDocument(args.source_pdf))
    out = Path('deliverables/topic2_full_review/corrections')
    out.mkdir(parents=True, exist_ok=True)
    sql = ['-- Only three Topic 2 figure payloads; no task, scoring, or Topic 1 changes.', 'BEGIN;']
    for vid, svg in rows.items():
        (out / (vid + '.svg')).write_text(svg, encoding='utf8')
        sql.append("UPDATE public.curriculum_visuals SET payload=jsonb_set(payload, "
                   "'{visual_contract,asset,inline_svg}', to_jsonb($mb_figure$"+svg+
                   "$mb_figure$::text), true), updated_at=now() WHERE visual_id='"+vid+"';")
    sql.append('COMMIT;')
    Path('sql/20261122_topic2_figure_review_corrections.sql').write_text('\n'.join(sql), encoding='utf8')
    print('Built three Topic 2 figure corrections.')

