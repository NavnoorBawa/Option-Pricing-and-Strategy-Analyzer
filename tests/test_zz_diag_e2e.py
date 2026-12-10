# TEMPORARY diagnostic (removed before merge): measures the Pricing tiles in CI's Chromium.
import json

import pytest

from test_theme import _open, app_url, chromium  # noqa: F401

_JS = """() => {
  const out = [...document.querySelectorAll('.st-key-pricing_tiles [data-testid=stMetric]')].map(card => {
    const w = card.style.width; card.style.width = 'max-content';
    const r = e => e ? Math.round(e.getBoundingClientRect().width * 1000) / 1000 : null;
    const textw = e => { if (!e) return null; const range = document.createRange(); range.selectNodeContents(e);
                         return Math.round(range.getBoundingClientRect().width * 1000) / 1000; };
    const v = card.querySelector('[data-testid=stMetricValue]');
    const d = card.querySelector('[data-testid=stMetricDelta]');
    const l = card.querySelector('[data-testid=stMetricLabel]');
    const res = {label: l.innerText, value: v.innerText, delta: d && d.innerText, natural: r(card),
      valueBox: r(v), valueText: textw(v), valueFont: getComputedStyle(v).fontSize,
      valueSpacing: getComputedStyle(v).letterSpacing, deltaBox: r(d), deltaText: textw(d), labelBox: r(l),
      labelText: textw(l), inner: r(card.firstElementChild), pad: getComputedStyle(card).paddingLeft,
      border: getComputedStyle(card).borderLeftWidth};
    card.style.width = w; return res; });
  const span = document.createElement('span'); document.body.appendChild(span);
  span.style.cssText = 'position:absolute;white-space:pre;font-family:"IBM Plex Sans";font-variant-numeric:tabular-nums slashed-zero';
  const chars = {};
  for (const [weight, size] of [[500, '22.75px'], [400, '12.25px']]) {
    span.style.fontWeight = weight; span.style.fontSize = size;
    for (const c of ['0','5','8',',','.','%','d','h',' ','5,813.91','15.44%','27d 17h','pair −0.29 bp','±3.39% of S']) {
      span.textContent = c; chars[weight + ':' + c] = span.getBoundingClientRect().width; }
  }
  return {tiles: out, chars, ua: navigator.userAgent, dpr: window.devicePixelRatio};
}"""


@pytest.mark.e2e
def test_diag(chromium, app_url):  # noqa: F811
    data = {}
    for query in ("?asof=2026-10-23T16:00", "?preset=Textbook&model=American+%28ALO%29"):
        page = _open(chromium, f"{app_url}/{query}", "light", 1440)
        try:
            data[query] = page.evaluate(_JS)
        finally:
            page.close()
    pytest.fail("DIAG " + json.dumps(data))
