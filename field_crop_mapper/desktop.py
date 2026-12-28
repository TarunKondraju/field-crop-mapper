"""Field Crop Mapper as a desktop program (PyQt5): no server and no browser.
python -m field_crop_mapper.desktop [--data FOLDER] [--work FOLDER]"""
import os, sys, re, csv, json, copy, math, time, argparse, threading, traceback, subprocess
import numpy as np, cv2
from PyQt5.QtCore import Qt, QTimer, QThread, QPointF, QRectF, pyqtSignal, QSettings
from PyQt5.QtGui import QImage, QPainter, QPen, QBrush, QColor, QPolygonF, QPainterPath, QFont
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton, QToolButton, QLineEdit,
                             QComboBox, QSlider, QProgressBar, QTableWidget, QTableWidgetItem, QListWidget,
                             QListWidgetItem, QScrollArea, QSplitter, QHBoxLayout, QVBoxLayout, QGridLayout,
                             QFileDialog, QMessageBox, QInputDialog, QHeaderView, QAbstractItemView, QSizePolicy, QLayout)

CROPS = {'Wheat': '#e6c200', 'Rice': '#2f7bd9', 'Maize': '#e8701a', 'Mustard': '#b450ff', 'Chickpea': '#c23b4e',
         'Sugarcane': '#2a9d4a', 'Mango': '#14b8a6', 'Citrus': '#a3d900', 'Grapes': '#8b2f8f', 'Other': '#888888'}
NETWORKS = ('unet', 'deeplab', 'segformer', 'dinov2')
GRID_HINT = ('Drag a block, its side or its corner. Shift+drag moves a whole line or the whole grid. '
             'Delete removes a block. Then click Split.')
SAME_STEPS = ['Click the TOP-LEFT corner of the first plot.',
              'Click the TOP-RIGHT corner of the first plot (this sets the width).',
              'Click the BOTTOM-LEFT corner of the first plot (this sets the height).',
              'Click the TOP-LEFT of every other column along the first row, and of every other plot down the first '
              'column. Enter makes the plots, Backspace removes a click.']
STYLE = """
QWidget{font-family:'Segoe UI';font-size:14px;color:#111}
QMainWindow,QScrollArea,#side,#main{background:#fff}
#side QWidget{font-size:16px}
QPushButton,QToolButton,QLineEdit,QComboBox{background:#fff;border:1px solid #999;border-radius:3px;padding:4px 8px}
QPushButton:checked{background:#1769aa;color:#fff}
QPushButton:disabled{color:#999}
#side QToolButton[section="true"]{border:0;border-bottom:1px solid #ccc;border-radius:0;background:#f4f6f8;
  font-weight:600;font-size:17px;padding:10px;text-align:left}
#side QToolButton[section="true"]:checked{background:#e3eef7}
QListWidget{border:1px solid #ccc;font-size:15px}
QListWidget::item{border-bottom:1px solid #eee;padding:3px}
QListWidget::item:selected{background:#cfe3f5;color:#111}
#side QTableWidget,#side QHeaderView::section{font-size:14px}
#side QHeaderView::section{padding:2px 4px}
#float{background:#fff;border:1px solid #999;border-radius:6px}
#floathead{background:#1769aa;color:#fff;font-weight:600;padding:6px}
QLabel[group="true"]{font-size:12px;color:#555;font-weight:600}
"""


# ---------------------------------------------------------------- geometry
def centre(p):
    return [sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p)]


def inside(p, poly):
    c, j = False, len(poly) - 1
    for i in range(len(poly)):
        a, b = poly[i], poly[j]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            c = not c
        j = i
    return c


def turned(pts, degrees, about):
    a = math.radians(degrees); c, s = math.cos(a), math.sin(a)
    return [[about[0] + (x - about[0]) * c - (y - about[1]) * s, about[1] + (x - about[0]) * s + (y - about[1]) * c]
            for x, y in pts]


def move_corner(p, i, w, free):
    """A corner of a rectangle keeps it a rectangle (Alt moves the corner freely)."""
    if len(p) != 4 or free:
        p[i] = list(w)
        return
    o, n, q = p[(i + 2) % 4], (i + 1) % 4, (i + 3) % 4

    def unit(a, b):
        d = (b[0] - a[0], b[1] - a[1]); l = math.hypot(*d) or 1
        return d[0] / l, d[1] / l
    u, v = unit(o, p[n]), unit(o, p[q])
    d = (w[0] - o[0], w[1] - o[1])
    a, b = d[0] * u[0] + d[1] * u[1], d[0] * v[0] + d[1] * v[1]
    p[n] = [o[0] + u[0] * a, o[1] + u[1] * a]
    p[q] = [o[0] + v[0] * b, o[1] + v[1] * b]
    p[i] = [o[0] + u[0] * a + v[0] * b, o[1] + u[1] * a + v[1] * b]


class Quad:
    def __init__(self, p):
        self.A, self.B, self.C, self.D = p
        self.lx = math.dist(self.A, self.B) or 1
        self.ly = math.dist(self.A, self.D) or 1

    def at(self, u, v):
        A, B, C, D = self.A, self.B, self.C, self.D
        t = (A[0] + (B[0] - A[0]) * u, A[1] + (B[1] - A[1]) * u)
        b = (D[0] + (C[0] - D[0]) * u, D[1] + (C[1] - D[1]) * u)
        return [t[0] + (b[0] - t[0]) * v, t[1] + (b[1] - t[1]) * v]

    def uv(self, q):
        A, B, D = self.A, self.B, self.D
        a, b, d = (B[0] - A[0], B[1] - A[1]), (D[0] - A[0], D[1] - A[1]), (q[0] - A[0], q[1] - A[1])
        det = a[0] * b[1] - a[1] * b[0] or 1
        return (d[0] * b[1] - d[1] * b[0]) / det, (a[0] * d[1] - a[1] * d[0]) / det


def parts(text):
    """"4" gives four equal parts; "2,1,1" gives parts in those proportions (or widths in metres)."""
    v = text.strip()
    try:
        if ',' not in v:
            return [1.0] * max(1, min(100, int(float(v or 1))))
        return [float(n) for n in v.split(',') if n.strip() and float(n) > 0]
    except ValueError:
        return [1.0]


def frame(p):
    """The box a grid is laid in: a four-corner shape itself, else the rectangle around it along its first edge."""
    if len(p) == 4:
        return p
    a, b = p[0], p[1]; l = math.dist(a, b) or 1
    x, y = (b[0] - a[0]) / l, (b[1] - a[1]) / l
    us = [(q[0] - a[0]) * x + (q[1] - a[1]) * y for q in p]
    vs = [(q[1] - a[1]) * x - (q[0] - a[0]) * y for q in p]
    at = lambda u, v: [a[0] + u * x - v * y, a[1] + u * y + v * x]
    return [at(min(us), min(vs)), at(max(us), min(vs)), at(max(us), max(vs)), at(min(us), max(vs))]


def area(p):
    return sum(a[0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * a[1] for i, a in enumerate(p)) / 2


def clip(poly, cell):
    """The part of the polygon inside one block."""
    turn = math.copysign(1, area(cell)); out = poly
    for i in range(4):
        if not out:
            break
        a, b = cell[i], cell[(i + 1) % 4]
        side = lambda q: turn * ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]))
        new = []
        for j, q in enumerate(out):
            r = out[(j + 1) % len(out)]; m, n = side(q), side(r)
            if m >= 0:
                new.append(q)
            if (m >= 0) != (n >= 0):
                t = m / (m - n)
                new.append([q[0] + (r[0] - q[0]) * t, q[1] + (r[1] - q[1]) * t])
        out = new
    return [q for j, q in enumerate(out) if math.dist(q, out[(j + 1) % len(out)]) > 0.05]


def same_rects(p):
    """Plots of one size from the clicks: first plot's top-left, top-right, bottom-left, then other starts."""
    if len(p) < 3:
        return []
    a, b = p[0], p[1]; l = math.dist(a, b)
    if not l > 2:
        return []
    rough = ((b[0] - a[0]) / l, (b[1] - a[1]) / l)
    col_clicks, row_clicks = [b], []
    for q in p[2:]:
        d = (q[0] - a[0], q[1] - a[1])
        u, v = d[0] * rough[0] + d[1] * rough[1], d[1] * rough[0] - d[0] * rough[1]
        if u > abs(v):
            col_clicks.append(q)
        elif abs(v) > 2:
            row_clicks.append(q)
    if not row_clicks:
        return []
    sx = sum(q[0] - a[0] for q in col_clicks); sy = sum(q[1] - a[1] for q in col_clicks)
    for q in row_clicks:
        dx, dy = q[0] - a[0], q[1] - a[1]
        s = math.copysign(1, dy * rough[0] - dx * rough[1])
        sx += s * dy; sy -= s * dx
    n = math.hypot(sx, sy)
    x = (sx / n, sy / n); y = (-x[1], x[0])
    U = lambda q: (q[0] - a[0]) * x[0] + (q[1] - a[1]) * x[1]
    V = lambda q: (q[0] - a[0]) * y[0] + (q[1] - a[1]) * y[1]
    w = U(b)
    ends = sorted((V(q) for q in row_clicks), key=abs); h = ends[0]
    cols = sorted([0] + [U(q) for q in col_clicks[1:]]); rows = [0] + ends[1:]
    at = lambda u, v: [a[0] + u * x[0] + v * y[0], a[1] + u * x[1] + v * y[1]]
    return [[at(u, v), at(u + w, v), at(u + w, v + h), at(u, v + h)] for v in rows for u in cols]


class Grid:
    def __init__(self, shape, w, h, g):
        self.shape, self.w, self.h, self.g = shape, w, h, g
        self.free = len(shape['pts']) != 4
        self.off, self.gone, self.sel = {}, set(), -1
        self.old, self.snapshot, self.drag = [], None, None

    def layout(self):
        q = Quad(frame(self.shape['pts']))

        def size(w, length):
            free = length - self.g * (len(w) - 1)
            return [free * x / sum(w) for x in w] if w and free > 0 else None
        return q, size(self.w, q.lx), size(self.h, q.ly)

    def base(self):
        q, w, h = self.layout(); out = []
        if not w or not h:
            return out
        y = 0
        for ch in h:
            x = 0
            for cw in w:
                c = [q.at(x / q.lx, y / q.ly), q.at((x + cw) / q.lx, y / q.ly),
                     q.at((x + cw) / q.lx, (y + ch) / q.ly), q.at(x / q.lx, (y + ch) / q.ly)]
                if self.free:
                    c = clip(self.shape['pts'], c)
                    if len(c) < 3 or abs(area(c)) < 4:
                        c = None
                out.append(c); x += cw + self.g
            y += ch + self.g
        return out

    def cells(self):
        """[index, points] of each block as it is now."""
        out = []
        for i, p in enumerate(self.base()):
            o = self.off.get(i)
            if self.free:
                pts = o or p
            else:
                pts = [[q[0] + o[j][0], q[1] + o[j][1]] if o else list(q) for j, q in enumerate(p)]
            if pts and i not in self.gone:
                out.append((i, pts))
        return out

    def set_cell(self, i, pts):
        if self.free:
            self.off[i] = pts
        else:
            b = self.base()[i]
            self.off[i] = [[q[0] - b[j][0], q[1] - b[j][1]] for j, q in enumerate(pts)]


# ---------------------------------------------------------------- the picture
class Canvas(QWidget):
    def __init__(self, app):
        super().__init__()
        self.a = app
        self.scale, self.ox, self.oy = 1.0, 0.0, 0.0
        self.drag = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(300, 200)

    def scr(self, p):
        return QPointF(p[0] * self.scale + self.ox, p[1] * self.scale + self.oy)

    def world(self, m):
        return [(m[0] - self.ox) / self.scale, (m[1] - self.oy) / self.scale]

    def fit(self, w, h):
        self.scale = min(self.width() / w, self.height() / h) or 1.0
        self.ox = self.oy = 0.0

    def near(self, p, m, d):
        q = self.scr(p)
        return math.hypot(q.x() - m[0], q.y() - m[1]) < d

    def near_side(self, a, b, m):
        p, q = self.scr(a), self.scr(b)
        dx, dy = q.x() - p.x(), q.y() - p.y()
        t = max(0, min(1, ((m[0] - p.x()) * dx + (m[1] - p.y()) * dy) / (dx * dx + dy * dy or 1)))
        return math.hypot(p.x() + t * dx - m[0], p.y() + t * dy - m[1]) < 6

    def poly(self, painter, pts, close=True, colour='#fff', width=1.0, fill=None, dash=False):
        path = QPainterPath()
        for i, p in enumerate(pts):
            path.lineTo(self.scr(p)) if i else path.moveTo(self.scr(p))
        if close:
            path.closeSubpath()
        pen = QPen(QColor(colour), width)
        if dash:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(fill if fill else Qt.NoBrush)
        painter.drawPath(path)

    def handle(self, painter, p, colour):
        q = self.scr(p)
        painter.fillRect(QRectF(q.x() - 4, q.y() - 4, 8, 8), QColor(colour))

    def paintEvent(self, e):
        a = self.a
        g = QPainter(self)
        g.fillRect(self.rect(), QColor('#222'))
        if a.img is None:
            return
        g.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
        g.save(); g.translate(self.ox, self.oy); g.scale(self.scale, self.scale)
        g.drawImage(0, 0, a.img)
        if a.over is not None:
            g.drawImage(0, 0, a.over)
        g.restore()
        g.setRenderHint(QPainter.Antialiasing)
        for key in ('fields', 'plots'):
            for i, s in enumerate(a.S[key]):
                on = key == a.layer and i == a.sel
                self.poly(g, s['pts'], True, '#fff' if on else ('#00e5ff' if key == 'fields' else '#ffd400'),
                          3 if on else (2 if key == 'fields' else 1.2))
                if on:
                    for p in s['pts']:
                        self.handle(g, p, '#fff')
                if key == a.layer and self.scale > 0.6:
                    g.setPen(QColor('#fff'))
                    g.drawText(self.scr(centre(s['pts'])) + QPointF(-6, 3), s['name'])
        for s in a.S[a.layer]:
            if a.marked(s):
                self.poly(g, s['pts'], True, '#fff', 3, QBrush(QColor(255, 255, 255, 60)))
        font = QFont('Segoe UI', 10, QFont.Bold)
        for s in a.S[a.layer]:                               # the crop written on each marked block
            if s.get('crop'):
                q = self.scr(centre(s['pts'])) + QPointF(0, 18)
                path = QPainterPath()
                path.addText(0, 0, font, s['crop'])
                path.translate(q.x() - path.boundingRect().width() / 2, q.y())
                g.strokePath(path, QPen(QColor('#000'), 3))
                g.fillPath(path, QColor(a.colour(s['crop'])))
        if a.draft:
            self.poly(g, a.draft, a.tool == 'rect', '#f0f', 2)
        if a.grid:
            for i, pts in a.grid.cells():
                on = i == a.grid.sel
                self.poly(g, pts, True, '#ff3df0', 3 if on else 2, dash=not on)
                if on:
                    for p in pts:
                        self.handle(g, p, '#ff3df0')
        if a.same is not None and a.same:
            p = a.same + ([a.same_mouse] if a.same_mouse else [])
            if len(p) < 3:
                self.poly(g, p, False, '#ff3df0', 2)
            else:
                for r in same_rects(p):
                    self.poly(g, r, True, '#ff3df0', 2, dash=True)
            g.setPen(QPen(QColor('#ff3df0'), 2))
            for q in a.same:
                c = self.scr(q)
                g.drawLine(c + QPointF(-7, 0), c + QPointF(7, 0)); g.drawLine(c + QPointF(0, -7), c + QPointF(0, 7))
        if a.box:
            g.setPen(QPen(QColor('#fff'), 1.5, Qt.DashLine)); g.setBrush(Qt.NoBrush)
            g.drawRect(QRectF(QPointF(*a.box[0]), QPointF(*a.box[1])).normalized())

    # ---- mouse ----
    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        m = e.pos()
        self.ox = m.x() - (m.x() - self.ox) * f
        self.oy = m.y() - (m.y() - self.oy) * f
        self.scale *= f
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self.a.tool == 'poly' and self.a.draft:
            self.a.finish_poly()
        else:
            self.mousePressEvent(e)

    def mousePressEvent(self, e):
        a = self.a
        self.setFocus()
        if a.img is None:
            return
        m = (e.x(), e.y()); w = self.world(m)
        left = e.button() == Qt.LeftButton
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        if not left:
            self.drag = {'pan': m}
            return
        if a.same is not None:
            a.same.append(w); a.same_ui(); self.update()
            return
        if a.tool == 'select' and a.grid and a.cur() is a.grid.shape:
            self.grid_press(m, w, shift)
            return
        if a.tool == 'poly':
            if not a.draft:
                a.draft = [w, list(w)]
            else:
                if len(a.draft) > 3 and self.near(a.draft[0], m, 10):
                    a.finish_poly()
                    return
                a.draft[-1] = w
                a.draft.append(list(w))
            self.update()
            return
        if a.tool == 'rect':
            a.draft = [w] * 4
            self.drag = {'rect': w}
            return
        shapes = a.S[a.layer]
        if not a.grid:
            if shift:
                a.box = [m, m]
                return
            top = next((s for s in reversed(shapes) if inside(w, s['pts'])), None)
            if ctrl:
                if not top:
                    self.drag = {'pan': m}
                    return
                chosen = a.chosen()
                if any(s is top for s in chosen):
                    chosen = [s for s in chosen if s is not top]
                else:
                    chosen.append(top)
                a.pick(chosen)
                return
            if top and len(a.multi()) > 1 and a.marked(top):
                a.push(); self.drag = {'many': w}
                return
            if a.multi():
                a.ms = []; a.refresh()
        s = a.cur()
        if s:
            v = next((i for i, p in enumerate(s['pts']) if self.near(p, m, 7)), -1)
            if v >= 0:
                a.push(); self.drag = {'vertex': v}
                return
        a.sel = next((i for i in range(len(shapes) - 1, -1, -1) if inside(w, shapes[i]['pts'])), -1)
        if a.sel >= 0:
            a.push(); self.drag = {'move': w}
        else:
            self.drag = {'pan': m}
        a.refresh()

    def grid_press(self, m, w, shift):
        a, G = self.a, self.a.grid
        if shift:
            v = next((i for i, p in enumerate(G.shape['pts']) if self.near(p, m, 8)), -1)
            line = self.line_at(m)
            if v >= 0:
                G.drag = {'type': 'box', 'v': v}
            elif line:
                G.drag = dict(type='line', axis=line[0], k=line[1])
            elif inside(w, G.shape['pts']):
                G.drag = {'type': 'grid', 'last': w}
            else:
                self.drag = {'pan': m}
            return
        hit = self.hit(m)
        if not hit:
            G.sel = -1; self.drag = {'pan': m}; self.update()
            return
        kind, i, pts, j = hit
        G.sel = i
        G.drag = {'type': kind, 'i': i, 'j': j, 'from': w, 'pts': pts}
        self.update()

    def hit(self, m):
        G = self.a.grid
        cells = sorted(G.cells(), key=lambda c: 0 if c[0] == G.sel else 1)
        for i, pts in cells:
            for j, p in enumerate(pts):
                if self.near(p, m, 7):
                    return 'corner', i, pts, j
        for i, pts in cells:
            for j, p in enumerate(pts):
                if self.near_side(p, pts[(j + 1) % len(pts)], m):
                    return 'side', i, pts, j
        for i, pts in cells:
            if inside(self.world(m), pts):
                return 'block', i, pts, None
        return None

    def line_at(self, m):
        G = self.a.grid
        q, w, h = G.layout()
        u, v = q.uv(self.world(m))
        for axis, sizes, length in ((0, w, q.lx), (1, h, q.ly)):
            if not sizes or not 0 <= (v if axis else u) <= 1:
                continue
            c = 0
            for k in range(1, len(sizes)):
                c += sizes[k - 1]
                t = (c + G.g * (k - 1) + G.g / 2) / length
                p = q.at(u, t) if axis else q.at(t, v)
                if self.near(p, m, max(8, G.g * self.scale / 2 + 4)):
                    return axis, k
        return None

    def grid_drag(self, m, w, alt):
        a, G = self.a, self.a.grid
        d = G.drag
        if d['type'] == 'line':
            q, ws, hs = G.layout()
            u, v = q.uv(w)
            axis, k = d['axis'], d['k']
            sizes = list(hs if axis else ws); length = q.ly if axis else q.lx
            before = sum(sizes[:k - 1]); two = sizes[k - 1] + sizes[k]; least = min(5, two / 2)
            x = (v if axis else u) * length - G.g * (k - 1) - G.g / 2 - before
            sizes[k - 1] = max(least, min(two - least, x)); sizes[k] = two - sizes[k - 1]
            setattr(G, 'h' if axis else 'w', sizes)
            (a.rows_in if axis else a.cols_in).setText(','.join('%.1f' % (s * 0.1) for s in sizes))
        elif d['type'] == 'box':
            move_corner(G.shape['pts'], d['v'], w, alt)
        elif d['type'] == 'grid':
            dx, dy = w[0] - d['last'][0], w[1] - d['last'][1]
            G.shape['pts'] = [[p[0] + dx, p[1] + dy] for p in G.shape['pts']]
            if G.free:
                G.off = {i: [[p[0] + dx, p[1] + dy] for p in o] for i, o in G.off.items()}
            d['last'] = w
        else:
            pts = [list(p) for p in d['pts']]
            mx, my = w[0] - d['from'][0], w[1] - d['from'][1]
            if d['type'] == 'block':
                pts = [[p[0] + mx, p[1] + my] for p in pts]
            elif d['type'] == 'corner':
                move_corner(pts, d['j'], w, alt)
            else:
                i, j = d['j'], (d['j'] + 1) % len(pts)
                ex, ey = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
                length = math.hypot(ex, ey) or 1
                if not alt:                                   # a side moves straight in or out
                    nx, ny = -ey / length, ex / length
                    k = mx * nx + my * ny; mx, my = nx * k, ny * k
                for k in (i, j):
                    pts[k] = [pts[k][0] + mx, pts[k][1] + my]
            G.set_cell(d['i'], pts)
        self.update()

    def mouseMoveEvent(self, e):
        a = self.a
        if a.img is None:
            return
        m = (e.x(), e.y()); w = self.world(m)
        alt = bool(e.modifiers() & Qt.AltModifier)
        d = self.drag
        if a.grid and a.grid.drag:
            self.grid_drag(m, w, alt)
            return
        if a.same is not None and not d:
            a.same_mouse = w; self.update()
            return
        if a.box:
            a.box[1] = m; self.update()
            return
        if a.tool == 'poly' and a.draft:
            a.draft[-1] = w; self.update()
            return
        if not d:
            shape = Qt.CrossCursor
            if a.grid and a.tool == 'select':
                hit = self.hit(m)
                if hit:
                    shape = {'block': Qt.SizeAllCursor, 'corner': Qt.SizeFDiagCursor}.get(hit[0], Qt.OpenHandCursor)
            self.setCursor(shape)
            return
        if 'pan' in d:
            self.ox += m[0] - d['pan'][0]; self.oy += m[1] - d['pan'][1]; d['pan'] = m
        elif 'rect' in d:
            s = d['rect']
            a.draft = [s, [w[0], s[1]], w, [s[0], w[1]]]
        elif 'many' in d or 'move' in d:
            key = 'many' if 'many' in d else 'move'
            dx, dy = w[0] - d[key][0], w[1] - d[key][1]
            for s in (a.chosen() if key == 'many' else [a.cur()]):
                s['pts'] = [[p[0] + dx, p[1] + dy] for p in s['pts']]
            d[key] = w
        elif 'vertex' in d:
            move_corner(a.cur()['pts'], d['vertex'], w, alt)
        self.update()

    def mouseReleaseEvent(self, e):
        a = self.a
        if a.grid and a.grid.drag:
            a.grid.drag = None
            return
        if a.box:
            p, q = self.world(a.box[0]), self.world(a.box[1]); a.box = None
            hit = [s for s in a.S[a.layer] if (centre(s['pts'])[0] - p[0]) * (centre(s['pts'])[0] - q[0]) <= 0
                   and (centre(s['pts'])[1] - p[1]) * (centre(s['pts'])[1] - q[1]) <= 0]
            a.pick([s for s in a.S[a.layer] if a.marked(s) or any(s is h for h in hit)])
            return
        d, self.drag = self.drag, None
        if not d:
            return
        if 'rect' in d:
            r, a.draft = a.draft, None
            if r and math.dist(r[0], r[2]) > 5:
                a.push(); a.add(r); a.set_tool('select')
        if 'pan' in d:
            self.update()
        else:
            a.changed()

    def keyPressEvent(self, e):
        a = self.a
        k, t = e.key(), e.text().lower()
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        enter = k in (Qt.Key_Return, Qt.Key_Enter)
        erase = k in (Qt.Key_Delete, Qt.Key_Backspace)
        step = {Qt.Key_BracketLeft: -0.5, Qt.Key_BracketRight: 0.5, Qt.Key_BraceLeft: -5, Qt.Key_BraceRight: 5}.get(k)
        if step is not None and shift and abs(step) < 1:
            step *= 10
        if a.same is not None:
            if enter:
                a.same_finish()
            elif k == Qt.Key_Escape:
                a.set_tool('select')
            elif k == Qt.Key_Backspace and a.same:
                a.same.pop(); a.same_ui(); self.update()
            return
        G = a.grid
        if G and k == Qt.Key_Escape:
            a.cancel_grid()
            return
        if G and G.sel >= 0 and (erase or step is not None):
            if erase:
                G.gone.add(G.sel); G.sel = -1
            else:
                pts = dict(G.cells()).get(G.sel)
                if pts:
                    G.set_cell(G.sel, turned(pts, step, centre(pts)))
            self.update()
            return
        if ctrl:
            if k == Qt.Key_Z:
                a.undo()
            elif k == Qt.Key_A:
                a.pick(list(a.S[a.layer]))
            return
        if step is not None:
            a.rotate(step)
        elif erase:
            a.delete()
        elif enter and a.draft:
            a.finish_poly()
        elif k == Qt.Key_Escape:
            a.draft = None; a.sel = -1; a.ms = []; a.refresh()
        elif t == 'v':
            a.set_tool('select')
        elif t == 'r':
            a.set_tool('rect')
        elif t == 'n':
            a.set_tool('poly')
        elif t == 'd':
            a.duplicate()
        elif t == 's':
            a.same_button()


# ---------------------------------------------------------------- small widgets
class Worker(QThread):
    """A slow job off the window's thread; then(result) or fail(message) runs back on it."""
    done = pyqtSignal(object, str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(), '')
        except BaseException as e:
            traceback.print_exc()
            self.done.emit(None, str(e) or e.__class__.__name__)


def button(text, fn=None, checkable=False, bold=False):
    b = QPushButton(text)
    b.setFocusPolicy(Qt.NoFocus)            # keys stay with the picture
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    if fn:
        b.clicked.connect(lambda _=False: fn())
    if bold:
        b.setStyleSheet('font-weight:600')
    return b


def row(*widgets):
    w = QWidget(); h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0); h.setSpacing(4)
    for x in widgets:
        if x is None:
            h.addStretch(1)
        elif isinstance(x, str):
            h.addWidget(QLabel(x))
        else:
            h.addWidget(x)
    return w


def label(text):
    l = QLabel(text); l.setWordWrap(True)
    return l


class Section(QWidget):
    def __init__(self, title, opened=None):
        super().__init__()
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        self.head = QToolButton(); self.head.setText(title); self.head.setCheckable(True)
        self.head.setProperty('section', True)
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon); self.head.setArrowType(Qt.RightArrow)
        self.head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed); self.head.setMinimumWidth(352); self.head.setFocusPolicy(Qt.NoFocus)
        self.body = QWidget(); self.lay = QVBoxLayout(self.body); self.lay.setContentsMargins(10, 8, 10, 10)
        self.body.hide()
        v.addWidget(self.head); v.addWidget(self.body)
        self.head.toggled.connect(self.toggle)
        self.opened = opened

    def toggle(self, on):
        self.head.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)
        if self.opened:
            self.opened(on)


class Floating(QFrame):
    """The draw and edit tools; drag by the blue bar, click the arrow to fold."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName('float')
        self.setAttribute(Qt.WA_StyledBackground)
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 6); v.setSpacing(0)
        self.head = QWidget(); self.head.setObjectName('floathead'); self.head.setAttribute(Qt.WA_StyledBackground)
        h = QHBoxLayout(self.head); h.setContentsMargins(8, 2, 4, 2)
        self.title = QLabel(); self.title.setStyleSheet('color:#fff')
        fold = button('▾'); fold.setStyleSheet('background:transparent;color:#fff;border:0')
        fold.clicked.connect(lambda: self.fold(fold))
        h.addWidget(self.title); h.addStretch(1); h.addWidget(fold)
        self.body = QWidget(); self.lay = QVBoxLayout(self.body); self.lay.setContentsMargins(8, 4, 8, 0); self.lay.setSpacing(3)
        v.addWidget(self.head); v.addWidget(self.body)
        v.setSizeConstraint(QLayout.SetFixedSize)     # always exactly as tall as what is in it
        self.head.setFixedWidth(270); self.body.setFixedWidth(270)
        self.grab_at = None
        self.moved = False

    def fold(self, b):
        show = not self.body.isVisible()
        self.body.setVisible(show); b.setText('▾' if show else '▸'); self.adjustSize()

    def mousePressEvent(self, e):
        if e.y() <= self.head.height():
            self.grab_at = e.pos()

    def mouseMoveEvent(self, e):
        if self.grab_at is not None:
            p = self.mapToParent(e.pos() - self.grab_at)
            par = self.parentWidget()
            self.move(max(0, min(par.width() - self.width(), p.x())), max(0, min(par.height() - 30, p.y())))
            self.moved = True

    def mouseReleaseEvent(self, e):
        self.grab_at = None


# ---------------------------------------------------------------- the window
class App(QMainWindow):
    def __init__(self):
        super().__init__()
        from . import config, core, copymarks, flights
        self.config, self.core, self.copymarks, self.flights_mod = config, core, copymarks, flights
        os.makedirs(config.WORK, exist_ok=True)
        self.settings = QSettings(os.path.join(config.WORK, 'settings.ini'), QSettings.IniFormat)
        self.P = None; self.RESULT = None
        self.img = None; self.over = None; self._img = None; self._over = None
        self.S = dict(fields=[], plots=[], cols=[])
        self.layer, self.tool, self.sel = 'fields', 'select', -1
        self.draft = None; self.box = None; self.grid = None; self.same = None; self.same_mouse = None
        self.ms = []; self.hist = []
        self.flights, self.at = [], -1
        self.workers = []; self.busy = False
        self.job = dict(running=False, text='', done=0.0, ok=None)
        self.colours = dict(CROPS)
        self.filling = False
        self.setWindowTitle('Field Crop Mapper')
        self.build()
        self.save_timer = QTimer(self, singleShot=True, interval=600); self.save_timer.timeout.connect(self.save_now)
        self.tick = QTimer(self, interval=500); self.tick.timeout.connect(self.follow); self.tick.start()
        for name in str(self.settings.value('crops', '') or '').split('|'):
            self.add_crop(name)

    # ---- the screen ----
    def build(self):
        side = QWidget(); side.setObjectName('side'); side.setAttribute(Qt.WA_StyledBackground)
        sl = QVBoxLayout(side); sl.setContentsMargins(0, 0, 0, 0); sl.setSpacing(0)
        self.sec = {}
        for i, (key, title) in enumerate((('open', 'Open data'), ('fields', 'Field boundaries'), ('soil', 'Soil and plants'),
                                          ('plots', 'Plot boundaries'), ('results', 'Results')), 1):
            s = Section('%d. %s' % (i, title), (lambda on, key=key: self.section(key, on)))
            self.sec[key] = s; sl.addWidget(s)
        sl.addStretch(1)

        o = self.sec['open'].lay
        o.addWidget(button('Choose picture folder…', self.choose_folder))
        o.addWidget(row(QLabel('<b>All flights</b>'), button('◂ Previous', lambda: self.go(max(0, self.at - 1))),
                        button('Next ▸', lambda: self.go(self.at + 1))))
        o.addWidget(row(QLabel('<font color="#168a2c">✓</font> yours  <font color="#e0a800">✓</font> to check'),
                        button('Next to check ▸', self.next_check)))
        self.accept_btn = button('✓ Yes, the copied marks are right', self.accept)
        self.accept_btn.setStyleSheet('background:#ffe27a;font-weight:600'); self.accept_btn.hide()
        o.addWidget(self.accept_btn)
        self.flight_box = QListWidget(); self.flight_box.setMinimumHeight(260); self.flight_box.setWordWrap(True)
        self.flight_box.setFocusPolicy(Qt.NoFocus)
        self.flight_box.itemClicked.connect(lambda it: self.go(self.flight_box.row(it)))
        o.addWidget(self.flight_box)
        self.path_in = {}
        for key, hint in (('ortho', 'Orthomosaic (required)'), ('dsm', 'DSM (optional)'), ('dtm', 'DTM (optional)')):
            self.path_in[key] = QLineEdit(); self.path_in[key].setPlaceholderText(hint)
            o.addWidget(row(self.path_in[key], button('…', lambda key=key: self.browse(key))))
        self.sowing_in = QLineEdit(); self.sowing_in.setPlaceholderText('yyyy-mm-dd')
        self.date_in = QLineEdit(); self.date_in.setPlaceholderText('yyyy-mm-dd')
        o.addWidget(row('Sowing date', self.sowing_in)); o.addWidget(row('Flight date', self.date_in))
        o.addWidget(label('Pixel size in cm (only if the image has no map scale)'))
        self.gsd_in = QLineEdit(); o.addWidget(self.gsd_in)
        o.addWidget(button('Open image', self.open_image, bold=True))
        self.height_info = label(''); o.addWidget(self.height_info)

        self.sec['fields'].lay.addWidget(label('Draw each field with the floating tools. You can also load them from a shapefile.'))
        self.sec['plots'].lay.addWidget(label('Draw plots with the floating tools, or find them from the soil gaps.'))
        for key in ('fields', 'plots'):
            self.sec[key].lay.addWidget(row(button('Load shapefile', self.load_shp), button('Save shapefile', self.save_shp)))
        self.minarea_in = QLineEdit('4'); self.gap_in = QLineEdit('0.4')
        self.sec['plots'].lay.addWidget(row('Smallest plot m²', self.minarea_in))
        self.sec['plots'].lay.addWidget(row('Gap m', self.gap_in))
        self.sec['plots'].lay.addWidget(button('Find plots from soil gaps', self.find_plots))

        s = self.sec['soil'].lay
        s.addWidget(button('Pick thresholds from this image', self.suggest))
        self.sliders = {}
        for key, text, lo, hi, step, start in (('green', 'Green', -0.05, 0.3, 0.005, 0.05),
                                                ('height', 'Height m', 0.05, 1.5, 0.05, 0.25), ('tree', 'Tree m', 1, 6, 0.1, 2.5)):
            sl_ = QSlider(Qt.Horizontal); sl_.setRange(0, int(round((hi - lo) / step))); sl_.setFocusPolicy(Qt.NoFocus)
            out = QLabel(); out.setMinimumWidth(48)
            self.sliders[key] = (sl_, lo, step, out)
            sl_.valueChanged.connect(lambda _v, key=key: self.show_th())
            sl_.sliderReleased.connect(self.preview)
            s.addWidget(row(text, sl_, out))
            self.set_th(key, start)
        s.addWidget(row(button('Show preview', self.preview), button('Hide', self.hide_over)))

        r = self.sec['results'].lay
        self.method = QComboBox(); self.method.setFocusPolicy(Qt.NoFocus)
        r.addWidget(row('Model', self.method))
        self.improve_btn = button('Improve this model with my marks', self.improve)
        r.addWidget(self.improve_btn); r.addWidget(button('Share it…', self.share))
        self.job_text = label(''); self.job_bar = QProgressBar(); self.job_text.hide(); self.job_bar.hide()
        r.addWidget(self.job_text); r.addWidget(self.job_bar)
        self.run_btn = button('Identify crop and area', self.run_model, bold=True)
        r.addWidget(self.run_btn); r.addWidget(button('Export table + map', self.export))
        self.run_text = label(''); self.run_bar = QProgressBar(); self.run_text.hide(); self.run_bar.hide()
        r.addWidget(self.run_text); r.addWidget(self.run_bar)
        self.results = QTableWidget(); self.results.setFocusPolicy(Qt.NoFocus); self.results.hide()
        self.results.verticalHeader().hide(); self.results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        r.addWidget(self.results)
        self.fill_methods()

        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(side)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); scroll.setFixedWidth(390)

        main = QWidget(); main.setObjectName('main')
        ml = QVBoxLayout(main); ml.setContentsMargins(0, 0, 0, 0); ml.setSpacing(0)
        self.msg = QLabel('Open an image to start.'); self.msg.setWordWrap(True)
        self.msg.setStyleSheet('color:#1769aa;padding:8px'); self.msg.setAlignment(Qt.AlignRight)
        self.canvas = Canvas(self)
        self.table = QTableWidget(); self.table.verticalHeader().hide(); self.table.hide()
        self.table.itemChanged.connect(self.cell_edited)
        self.table.cellClicked.connect(self.cell_clicked)
        split = QSplitter(Qt.Vertical); split.addWidget(self.canvas); split.addWidget(self.table)
        split.setStretchFactor(0, 4); split.setStretchFactor(1, 1)
        ml.addWidget(self.msg); ml.addWidget(split, 1)
        self.build_tools()

        central = QWidget(); h = QHBoxLayout(central); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(0)
        h.addWidget(scroll); h.addWidget(main, 1)
        self.setCentralWidget(central)
        self.sec['open'].head.setChecked(True)

    def build_tools(self):
        f = self.float = Floating(self.canvas)
        lay = f.lay

        def group(title):
            l = QLabel(title.upper()); l.setProperty('group', True); lay.addWidget(l)
        group('Crop of the selected block')
        self.crop_pick = QComboBox(); self.crop_pick.setFocusPolicy(Qt.NoFocus)
        self.crop_pick.addItem('Choose a crop…', '')
        for n in CROPS:
            self.crop_pick.addItem(n, n)
        self.crop_pick.activated.connect(self.crop_chosen)
        lay.addWidget(self.crop_pick)
        self.own_in = QLineEdit(); self.own_in.setPlaceholderText('Another crop: type its name')
        self.own_in.returnPressed.connect(self.own_crop)
        lay.addWidget(row(self.own_in, button('Add', self.own_crop)))
        lay.addWidget(button('Copy marks to this field, all season', self.copy_marks))
        lay.addWidget(button('Bring marks here from other photos', self.bring_marks))
        group('Draw')
        self.tool_btn = {'rect': button('Rectangle (R)', lambda: self.set_tool('rect'), True),
                         'poly': button('Polygon (N)', lambda: self.set_tool('poly'), True),
                         'same': button('Same size (S)', self.same_button, True),
                         'select': button('Select (V)', lambda: self.set_tool('select'), True)}
        lay.addWidget(row(self.tool_btn['rect'], self.tool_btn['poly']))
        lay.addWidget(self.tool_btn['same'])
        group('Select and edit')
        lay.addWidget(row(self.tool_btn['select'], button('Select all', lambda: self.pick(list(self.S[self.layer])))))
        lay.addWidget(row(button('Invert', self.invert), button('Copy (D)', self.duplicate)))
        lay.addWidget(row(button('Delete', self.delete), button('Undo', self.undo)))
        self.tolayer_btn = button('Make it a plot', self.to_layer); lay.addWidget(self.tolayer_btn)
        self.grid_box = QWidget(); g = QVBoxLayout(self.grid_box); g.setContentsMargins(0, 0, 0, 0); g.setSpacing(3)
        l = QLabel('SPLIT INTO A GRID'); l.setProperty('group', True); g.addWidget(l)
        self.cols_in = QLineEdit('4'); self.rows_in = QLineEdit('2'); self.ggap_in = QLineEdit('0.5')
        for text, box in (('columns', self.cols_in), ('rows', self.rows_in), ('gap m', self.ggap_in)):
            box.textEdited.connect(lambda _t: self.start_grid())
            box.setToolTip('A number for equal parts, or sizes like 2,1,1')
            lbl = QLabel(text); lbl.setFixedWidth(64)
            g.addWidget(row(lbl, box))
        g.addWidget(row(button('Split', self.split), button('Edit grid', self.edit_grid)))
        lay.addWidget(self.grid_box)
        group('Table')
        self.table_btn = button('Show table', self.toggle_table)
        lay.addWidget(row(self.table_btn, button('Add column', self.add_column)))
        self.tool_btn['select'].setChecked(True)
        f.hide()

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self.place_float)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self.place_float)

    def place_float(self):
        self.float.adjustSize()
        if not self.float.moved:
            self.float.move(max(0, self.canvas.width() - self.float.width() - 12), 8)

    def section(self, key, on):
        if key not in ('fields', 'plots'):
            return
        if on:
            other = 'plots' if key == 'fields' else 'fields'
            self.sec[other].head.setChecked(False)
            self.float.title.setText('Field tools' if key == 'fields' else 'Plot tools')
            self.grid_box.setVisible(key == 'plots'); self.tool_btn['same'].setVisible(key == 'plots')
            if self.layer != key:
                self.set_layer(key)
            self.float.show(); self.place_float()
        elif not self.sec['fields'].head.isChecked() and not self.sec['plots'].head.isChecked():
            self.float.hide(); self.set_tool('select')
        self.refresh()

    def say(self, text):
        self.msg.setText(text)

    def fail(self, text):
        self.say(text)
        QMessageBox.warning(self, 'Field Crop Mapper', text)

    def confirm(self, text):
        return QMessageBox.question(self, 'Field Crop Mapper', text) == QMessageBox.Yes

    def work(self, fn, then=None, failed=None):
        """Run a slow job without freezing the window. One at a time."""
        if self.busy:
            self.say('Please wait, the last step is still running.')
            return
        self.busy = True
        w = Worker(fn)

        def finished(result, error):
            self.busy = False
            QApplication.restoreOverrideCursor()
            if error:
                (failed or self.fail)(error)
            elif then:
                then(result)
        w.done.connect(finished)
        w.finished.connect(lambda: self.workers.remove(w) if w in self.workers else None)
        self.workers.append(w)
        QApplication.setOverrideCursor(Qt.BusyCursor)
        w.start()

    # ---- shapes ----
    def cur(self):
        return self.S[self.layer][self.sel] if 0 <= self.sel < len(self.S[self.layer]) else None

    def multi(self):
        return [s for s in self.S[self.layer] if self.marked(s)]

    def marked(self, s):
        return any(s is m for m in self.ms)

    def chosen(self):
        m = self.multi()
        return m if m else ([self.cur()] if self.cur() else [])

    def pick(self, shapes):
        self.ms = list(shapes)
        self.sel = next((i for i, s in enumerate(self.S[self.layer]) if len(shapes) == 1 and s is shapes[0]), -1)
        self.refresh()
        if len(shapes) > 1:
            self.say('%d selected. Delete, D to copy, drag to move, [ ] to rotate, or type in the table to set all.' % len(shapes))

    def push(self):
        self.hist.append(json.dumps(self.S))
        del self.hist[:-100]

    def changed(self):
        self.refresh()
        self.save_timer.start()

    def refresh(self):
        if self.grid and self.cur() is not self.grid.shape:
            self.grid = None
        self.tolayer_btn.setText('Make it a field' if self.layer == 'plots' else 'Make it a plot')
        self.fill_table()
        self.canvas.update()

    def next_name(self, layer=None):
        layer = layer or self.layer
        used = {s['name'] for s in self.S[layer]}
        pre, n = 'F' if layer == 'fields' else 'P', 1
        while pre + str(n) in used:
            n += 1
        return pre + str(n)

    def add(self, pts):
        self.S[self.layer].append(dict(name=self.next_name(), crop='', attrs={}, pts=[list(p) for p in pts]))
        self.sel = len(self.S[self.layer]) - 1

    def set_layer(self, layer):
        self.layer, self.sel, self.ms = layer, -1, []
        self.refresh()

    def set_tool(self, tool):
        self.tool, self.draft = tool, None
        self.same = [] if tool == 'same' else None
        self.same_mouse = None
        for k, b in self.tool_btn.items():
            b.setChecked(k == tool)
        self.same_ui()
        self.canvas.update()

    def finish_poly(self):
        d = []
        for i, p in enumerate((self.draft or [])[:-1]):
            if not i or math.dist(p, self.draft[i - 1]) * self.canvas.scale > 3:
                d.append(p)
        self.draft = None
        if len(d) > 2:
            self.push(); self.add(d)
        self.set_tool('select')
        self.changed()

    def delete(self):
        chosen = self.chosen()
        if not chosen:
            return
        many = bool(self.multi())
        self.push()
        self.S[self.layer] = [s for s in self.S[self.layer] if not any(s is c for c in chosen)]
        self.ms, self.sel = [], -1
        if many:
            self.say('%d deleted. Undo brings them back.' % len(chosen))
        self.changed()

    def duplicate(self):
        chosen = self.chosen()
        if not chosen:
            return
        self.push()
        made = []
        for s in chosen:
            c = copy.deepcopy(s); c.pop('grid', None); c.pop('cell', None)
            c['pts'] = [[p[0] + 15, p[1] + 15] for p in c['pts']]
            c['name'] = self.next_name()
            self.S[self.layer].append(c); made.append(c)
        self.pick(made)
        self.changed()

    def undo(self):
        if self.hist:
            self.S = json.loads(self.hist.pop())
            self.sel, self.ms, self.grid = -1, [], None
            self.changed()

    def rotate(self, degrees):
        chosen = self.chosen()
        if not chosen:
            return
        self.push()
        about = centre([centre(s['pts']) for s in chosen])
        for s in chosen:
            s['pts'] = turned(s['pts'], degrees, about)
        self.changed()

    def invert(self):
        now = self.chosen()
        self.pick([s for s in self.S[self.layer] if not any(s is c for c in now)])

    def to_layer(self):
        chosen = self.chosen()
        if not chosen:
            self.say('Select an outline first.')
            return
        self.push()
        to = 'fields' if self.layer == 'plots' else 'plots'
        self.S[self.layer] = [s for s in self.S[self.layer] if not any(s is c for c in chosen)]
        for s in chosen:
            s.pop('grid', None); s.pop('cell', None)
            s['name'] = self.next_name(to)
            self.S[to].append(s)
        self.ms, self.sel = [], -1
        self.say('%d moved to %s.' % (len(chosen), to))
        self.changed()

    # ---- same-size plots ----
    def same_ui(self):
        n = len(same_rects(self.same)) if self.same and len(self.same) > 2 else 0
        self.tool_btn['same'].setText('Make %d plots' % n if n else 'Same size (S)')
        if self.same is not None:
            self.say(SAME_STEPS[min(len(self.same), 3)])

    def same_button(self):
        if self.img is None:
            self.say('Open an image first.')
        elif self.same and len(self.same) > 2:
            self.same_finish()
        else:
            self.grid = None
            self.set_tool('same')

    def same_finish(self):
        rects = same_rects(self.same) if self.same and len(self.same) > 2 else []
        if not rects:
            self.say('Mark the first plot with three clicks first.')
            return
        self.push()
        if self.layer != 'plots':
            self.sec['plots'].head.setChecked(True)
            self.set_layer('plots')
        for r in rects:
            self.add(r)
        self.set_tool('select'); self.sel = -1
        self.say('%d plots made.' % len(rects))
        self.changed()

    # ---- grid ----
    def start_grid(self):
        s = self.cur()
        if not s or len(s['pts']) < 3:
            self.grid = None
            self.say('Select a polygon or rectangle first.')
            self.canvas.update()
            return False
        try:
            gap = max(0.0, float(self.ggap_in.text() or 0)) / 0.1
        except ValueError:
            gap = 0.0
        was = self.grid if self.grid and self.grid.shape is s else None
        G = Grid(s, parts(self.cols_in.text()), parts(self.rows_in.text()), gap)
        if was:
            G.old, G.snapshot = was.old, was.snapshot
            if len(was.w) == len(G.w) and len(was.h) == len(G.h):
                G.off, G.gone, G.sel = was.off, was.gone, was.sel
        self.grid = G
        self.say(GRID_HINT if G.base() else 'The gap is too large for this box.')
        self.canvas.update()
        return True

    def cancel_grid(self):
        if self.grid.snapshot:
            self.S = json.loads(self.grid.snapshot)
            self.sel, self.grid = -1, None
            self.say('Grid left as it was.')
            self.changed()
        else:
            self.grid = None
            self.canvas.update()

    def split(self):
        if not (self.grid and self.cur() is self.grid.shape) and not self.start_grid():
            return
        G = self.grid
        cells = G.cells()
        if not cells:
            self.say('The gap is too large for this box.')
            return
        info = dict(id=int(time.time() * 1000), box=copy.deepcopy(G.shape['pts']), w=G.w, h=G.h, g=G.g)
        self.push()
        if self.layer == 'plots':
            del self.S['plots'][self.sel]
        start, self.layer = self.layer, 'plots'
        for i, pts in cells:
            self.add(pts)
            s = self.S['plots'][-1]
            s['grid'], s['cell'] = info, i
            old = next((p for p in G.old if p.get('cell') == i), None)
            if old:
                s.update(name=old['name'], crop=old.get('crop', ''), attrs=old.get('attrs', {}))
        self.layer, self.sel, self.grid = start, -1, None
        self.say('%d blocks made. To change them, select one and click Edit grid.' % len(cells))
        self.changed()

    def edit_grid(self):
        s = self.cur() if self.layer == 'plots' else None
        if not s or not s.get('grid'):
            self.say('Open Plot boundaries, then select a block that was made with Split.')
            return
        info, snapshot = s['grid'], json.dumps(self.S)
        self.push()
        old = [p for p in self.S['plots'] if p.get('grid') and p['grid']['id'] == info['id']]
        self.S['plots'] = [p for p in self.S['plots'] if not any(p is q for q in old)]
        box = dict(name='box', crop='', attrs={}, pts=copy.deepcopy(info['box']))
        self.S['plots'].append(box); self.sel, self.ms = len(self.S['plots']) - 1, []
        G = Grid(box, list(info['w']), list(info['h']), info['g'])
        G.old, G.snapshot = old, snapshot
        for i, p in enumerate(G.base()):                     # keep every change made to single blocks
            o = next((q for q in old if q.get('cell') == i), None)
            if not o:
                G.gone.add(i)
            elif p and not (len(o['pts']) == len(p) and all(math.dist(v, p[j]) < 0.5 for j, v in enumerate(o['pts']))) \
                    and (G.free or len(o['pts']) == 4):
                G.set_cell(i, o['pts'])
        for field, sizes in ((self.cols_in, info['w']), (self.rows_in, info['h'])):
            if all(x == sizes[0] for x in sizes):
                field.setText(str(len(sizes)))
            else:
                k = 0.1 if any(x > 10 for x in sizes) else 1
                field.setText(','.join('%g' % round(x * k, 1) for x in sizes))
        self.ggap_in.setText('%g' % round(info['g'] * 0.1, 2))
        self.set_tool('select')
        self.grid = G
        self.refresh()
        self.say('Grid re-opened. ' + GRID_HINT + ' Esc cancels.')

    # ---- attribute table ----
    def toggle_table(self):
        show = self.table.isHidden()
        self.table.setVisible(show)
        self.table_btn.setText('Hide table' if show else 'Show table')
        self.fill_table()

    def fill_table(self):
        if self.table.isHidden():
            return
        self.filling = True
        keys = ['name', 'crop'] + self.S['cols']
        shapes = self.S[self.layer]
        t = self.table
        t.setColumnCount(len(keys)); t.setRowCount(len(shapes))
        t.setHorizontalHeaderLabels(['name', 'crop (blank = let the model decide)'] + self.S['cols'])
        for i, s in enumerate(shapes):
            for j, k in enumerate(keys):
                v = s.get(k, '') if k in ('name', 'crop') else s.get('attrs', {}).get(k, '')
                item = QTableWidgetItem(str(v or ''))
                if i == self.sel or self.marked(s):
                    item.setBackground(QColor('#fff3b0'))
                t.setItem(i, j, item)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.filling = False

    def cell_clicked(self, i, j):
        shapes = self.S[self.layer]
        if i >= len(shapes):
            return
        s = shapes[i]
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            chosen = self.chosen()
            chosen = [x for x in chosen if x is not s] if any(x is s for x in chosen) else chosen + [s]
            QTimer.singleShot(0, lambda: self.pick(chosen))
        elif not self.marked(s):
            self.ms, self.sel = [], i
            self.canvas.update()

    def cell_edited(self, item):
        if self.filling:
            return
        s = self.S[self.layer][item.row()]
        key = (['name', 'crop'] + self.S['cols'])[item.column()]
        value = item.text()
        self.push()
        targets = self.multi() if key != 'name' and self.marked(s) and len(self.multi()) > 1 else [s]
        for t in targets:
            if key in ('name', 'crop'):
                t[key] = value
            else:
                t.setdefault('attrs', {})[key] = value
        QTimer.singleShot(0, self.changed)

    def add_column(self):
        name, ok = QInputDialog.getText(self, 'Add column', 'Column name:')
        name = name.strip()[:10]
        if ok and name and name not in ('name', 'crop') and name not in self.S['cols']:
            self.push(); self.S['cols'].append(name)
            if self.table.isHidden():
                self.toggle_table()
            self.changed()

    # ---- crops ----
    def colour(self, crop):
        return self.colours.get(crop, '#ffffff')

    def add_crop(self, name):
        name = re.sub(r'\s+', ' ', str(name).strip())[:30]
        if not name:
            return None
        have = next((k for k in self.colours if k.lower() == name.lower()), None)
        if have:
            return have
        name = name[0].upper() + name[1:]
        h = 0
        for ch in name:
            h = (h * 37 + ord(ch)) % 360
        self.colours[name] = QColor.fromHsl(h, 178, 115).name()
        self.crop_pick.insertItem(self.crop_pick.findData('Other'), name, name)
        self.settings.setValue('crops', '|'.join(k for k in self.colours if k not in CROPS))
        return name

    def mark_crop(self, name):
        chosen = self.chosen()
        if not chosen:
            self.say('Draw or select a block first.')
            return
        self.push()
        for s in chosen:
            s['crop'] = name
        self.changed()
        self.say('%s marked %s.' % (', '.join(s['name'] for s in chosen), name))
        if 0 <= self.at < len(self.flights):
            self.flights[self.at]['marked'] = sorted({s['crop'] for k in ('fields', 'plots') for s in self.S[k] if s.get('crop')})
            self.paint_flights()

    def crop_chosen(self, i):
        name = self.crop_pick.itemData(i)
        self.crop_pick.setCurrentIndex(0)
        if name:
            self.mark_crop(name)

    def own_crop(self):
        name = self.add_crop(self.own_in.text())
        if not name:
            return
        self.own_in.clear(); self.canvas.setFocus()
        if self.chosen():
            self.mark_crop(name)
        else:
            self.say(name + ' added to the list. Draw or select a block, then choose it.')

    # ---- files ----
    def browse(self, key):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose a file', self.path_in[key].text() or self.config.DATA,
                                              'GeoTIFF (*.tif *.tiff);;All files (*.*)')
        if path:
            self.path_in[key].setText(os.path.normpath(path))

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, 'Folder holding the orthomosaics', self.config.DATA)
        if path:
            self.config.DATA = os.path.normpath(path)
            os.environ['FCM_DATA'] = self.config.DATA
            self.settings.setValue('data', self.config.DATA)
            self.at = -1
            self.list_flights()

    def save_path(self):
        return self.flights_mod.saved_file(self.P.ortho)

    def save_now(self):
        self.save_timer.stop()
        if self.P is None or self.img is None:
            return
        os.makedirs(os.path.dirname(self.save_path()), exist_ok=True)
        json.dump(self.S, open(self.save_path(), 'w'))

    def load_picture(self, then=None, failed=None):
        ortho = self.path_in['ortho'].text().strip('" ')
        if not ortho:
            self.say('Choose an orthomosaic first.')
            return
        args = [ortho, self.path_in['dsm'].text().strip('" '), self.path_in['dtm'].text().strip('" '), self.sowing_in.text().strip()]
        gsd = self.gsd_in.text().strip()
        self.save_now()
        self.say('Opening the image…')

        def load():
            P = self.core.Project(*args, float(gsd or 0))
            saved = self.flights_mod.saved_file(P.ortho)
            return P, json.load(open(saved)) if os.path.exists(saved) else None

        def show(result):
            P, saved = result
            self.P, self.RESULT = P, None
            self._img = np.ascontiguousarray(P.img)
            self.img = QImage(self._img.data, P.w, P.h, P.w * 3, QImage.Format_BGR888)
            self.over = None
            self.S = saved or dict(fields=[], plots=[], cols=[])
            for k in ('fields', 'plots', 'cols'):
                self.S.setdefault(k, [])
            self.sel, self.ms, self.hist, self.grid = -1, [], [], None
            self.results.hide()
            self.canvas.fit(P.w, P.h)
            self.height_info.setText('Height: ' + P.height_source)
            self.say('Image and your saved boundaries loaded.' if saved else 'Image loaded. Draw the field boundaries.')
            self.settings.setValue('last', json.dumps(args + [gsd]))
            self.set_tool('select')
            self.refresh()
            if then:
                then()
        self.work(load, show, failed)

    def open_image(self):
        self.load_picture()

    def open_last(self):
        try:
            last = json.loads(self.settings.value('last', '') or 'null')
        except ValueError:
            last = None
        if last and os.path.exists(last[0]):
            for box, v in zip((self.path_in['ortho'], self.path_in['dsm'], self.path_in['dtm'], self.sowing_in, self.gsd_in), last):
                box.setText(v or '')
            self.load_picture()

    def need_image(self):
        if self.P is None:
            self.say('Open an image first.')
            return True
        return False

    def load_shp(self):
        if self.need_image():
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Load shapefile', self.config.DATA, 'Shapefile (*.shp)')
        if not path:
            return

        def done(shapes):
            self.push()
            self.S[self.layer] = shapes
            for s in shapes:
                for k in s['attrs']:
                    if k not in self.S['cols']:
                        self.S['cols'].append(k)
            self.sel, self.ms = -1, []
            self.say('%d shapes loaded into %s.' % (len(shapes), self.layer))
            self.changed()
        self.work(lambda: self.P.read_shapes(path), done)

    def save_shp(self):
        if self.need_image():
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save shapefile', self.config.DATA, 'Shapefile (*.shp)')
        if not path:
            return
        if not path.lower().endswith('.shp'):
            path += '.shp'
        layer, shapes = self.layer, copy.deepcopy(self.S[self.layer])
        self.work(lambda: self.P.write_shapes(path, shapes), lambda _: self.say('%s saved to %s' % (layer, path)))

    # ---- soil and plants ----
    def set_th(self, key, value):
        s, lo, step, _ = self.sliders[key]
        s.setValue(int(round((value - lo) / step)))
        self.show_th()

    def show_th(self):
        for s, lo, step, out in self.sliders.values():
            out.setText('%g' % round(lo + s.value() * step, 3))

    def th(self):
        return {k: round(lo + s.value() * step, 3) for k, (s, lo, step, _) in self.sliders.items()}

    def set_overlay(self, a):
        self._over = np.ascontiguousarray(a)
        h, w = a.shape[:2]
        self.over = QImage(self._over.data, w, h, w * 4, QImage.Format_ARGB32)
        self.canvas.update()

    def hide_over(self):
        self.over = None
        self.canvas.update()

    def suggest(self):
        if self.need_image():
            return
        fields = [f['pts'] for f in self.S['fields']]

        def done(values):
            for k, v in values.items():
                self.set_th(k, v)
            self.preview()
        self.work(lambda: self.P.suggest(fields), done)

    def preview(self):
        if self.need_image():
            return
        fields, th = [f['pts'] for f in self.S['fields']], self.th()

        def done(a):
            self.set_overlay(a)
            self.say('Check the preview. Move a slider if soil or plants are wrong.')
        self.work(lambda: self.P.preview(fields, th), done)

    def find_plots(self):
        if self.need_image():
            return
        if not self.S['fields']:
            self.say('Draw a field boundary first.')
            return
        if self.S['plots'] and not self.confirm('This replaces your %d plots. Go ahead?' % len(self.S['plots'])):
            return
        fields, th = [f['pts'] for f in self.S['fields']], self.th()
        try:
            least, gap = float(self.minarea_in.text() or 4), float(self.gap_in.text() or 0.4)
        except ValueError:
            self.say('Smallest plot and gap must be numbers.')
            return

        def done(found):
            self.push()
            self.S['plots'] = [dict(name='P%d' % (i + 1), crop='', attrs={}, pts=p) for i, p in enumerate(found)]
            self.sel, self.ms = -1, []
            self.say('%d plots found. Edit any that are wrong.' % len(found))
            self.changed()
        self.work(lambda: self.P.find_plots(fields, th, least, gap), done)

    # ---- models ----
    def fill_methods(self):
        from . import methods
        have = methods.available()
        now = self.method.currentData()
        self.method.clear()
        items = [(k, v, k in have) for k, v in methods.LABELS.items()]
        items.append(('together', 'All trained methods together', len(have) >= 3))
        for k, v, ready in items:
            self.method.addItem(v if ready else v + ' (not trained)', k)
            if not ready:
                self.method.model().item(self.method.count() - 1).setEnabled(False)
        first = now or ('segformer' if 'segformer' in have else next((k for k, _, ready in items if ready), None))
        if first:
            self.method.setCurrentIndex(self.method.findData(first))

    def run_model(self):
        if self.need_image():
            return
        if not self.S['fields']:
            self.say('Draw at least one field boundary first.')
            return
        data = dict(fields=copy.deepcopy(self.S['fields']), plots=copy.deepcopy(self.S['plots']), th=self.th(),
                    date=self.date_in.text().strip(), method=self.method.currentData())

        def go():
            from . import methods
            methods.PROGRESS.update(text='Finding plants and soil', done=0.0)
            return self.P.results(data['fields'], data['plots'], data['th'], data['date'], data['method'])

        def done(result):
            rows, over = result
            self.RESULT = (rows, over, data)
            self.run_finished()
            self.set_overlay(over)
            together = data['method'] == 'together'
            head = ['name', 'crop', 'ha', 'stage'] + (['agree'] if together else [])
            shown = sorted(rows, key=lambda r: r['kind'] == 'plot')
            t = self.results
            t.setColumnCount(len(head)); t.setRowCount(len(shown)); t.setHorizontalHeaderLabels(head)
            for i, x in enumerate(shown):
                cells = [x['name'], x['crop'] + (' ?' if x['ask'] else ''), x['area_ha'], x['stage']]
                if together:
                    cells.append('%d%%' % round(100 * x['agree']) if isinstance(x.get('agree'), (int, float)) else '')
                for j, v in enumerate(cells):
                    item = QTableWidgetItem(str(v))
                    if x['ask']:
                        item.setBackground(QColor('#ffe0e0'))
                    t.setItem(i, j, item)
            fit = t.horizontalHeader()
            fit.setSectionResizeMode(QHeaderView.ResizeToContents); fit.setSectionResizeMode(0, QHeaderView.Stretch)
            t.setWordWrap(True); t.show(); t.resizeRowsToContents()
            t.setMinimumHeight(min(360, t.verticalHeader().length() + t.horizontalHeader().height() + 24))
            self.say('Rows marked ? are unsure: please type the right crop in the table and run again.'
                     if any(r['ask'] for r in rows) else 'Done.')

        def failed(error):
            self.run_finished()
            self.fail('Could not finish: ' + error)
        if self.busy:
            self.say('Please wait, the last step is still running.')
            return
        self.say('Identifying crops…')
        self.run_started = time.time()
        self.run_btn.setEnabled(False); self.results.hide(); self.run_text.show(); self.run_bar.show()
        self.work(go, done, failed)

    def run_finished(self):
        self.run_btn.setEnabled(True); self.run_text.hide(); self.run_bar.hide()

    def export(self):
        if not self.RESULT:
            self.say('Identify the crop first.')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export table + map', self.config.DATA, 'CSV table (*.csv)')
        if not path:
            return
        if not path.lower().endswith('.csv'):
            path += '.csv'
        rows, over, d = self.RESULT
        img = self.P.img

        def write():
            cols = ['kind', 'name', 'crop', 'confidence', 'area_ha', 'soil_ha', 'stage', 'agree']
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
            a = over[..., 3:4].astype(np.float32) / 255
            m = (img * (1 - a) + over[..., :3] * a).astype(np.uint8)
            for s in d['fields'] + d['plots']:
                cv2.polylines(m, [np.round(np.array(s['pts'])).astype(np.int32)], True, (255, 255, 255), 2)
            for s, r in zip(d['fields'], rows):
                c = np.array(s['pts']).mean(0).astype(int)
                for i, t in enumerate([r['name'], '%s %.2f ha' % (r['crop'], r['area_ha']), r['stage']]):
                    org = (int(c[0]) - 80, int(c[1]) + 30 * i)
                    cv2.putText(m, t, org, 0, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(m, t, org, 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            ok, png = cv2.imencode('.png', m)
            png.tofile(os.path.splitext(path)[0] + '_map.png')
        self.work(write, lambda _: self.say('Saved the table and map.'))

    def improve(self):
        name = self.method.currentData()
        if name not in NETWORKS:
            self.fail('Only U-Net, DeepLabv3, SegFormer and DINOv2 can be improved here.')
            return
        if self.job['running']:
            self.say('Training is already running.')
            return
        if not self.confirm('Train the chosen model further on all your marked blocks? '
                            'This needs a graphics card and can take an hour or more.'):
            return
        self.save_now()
        self.start_improve(name)

    def start_improve(self, name, *extra):
        self.job.update(running=True, text='Starting', done=0.0, ok=None)
        env = dict(os.environ, FCM_DATA=self.config.DATA, FCM_WORK=self.config.WORK, PYTHONIOENCODING='utf-8')
        python = sys.executable.replace('pythonw.exe', 'python.exe')
        proc = subprocess.Popen([python, '-u', '-m', 'field_crop_mapper.improve', name, *extra], env=env, text=True,
                                encoding='utf-8', errors='replace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.proc = proc
        self.job_text.show(); self.job_bar.show(); self.improve_btn.setEnabled(False)

        def watch():
            job, last = self.job, ''
            for line in proc.stdout:
                print(line, end='', flush=True)
                last = line.strip() or last
                m = re.search(r'step (\d+) / (\d+)', line)
                if line.startswith('STAGE '):
                    marks = (('Making', 0.02), ('Testing the pub', 0.1), ('Training', 0.15), ('Testing the new', 0.9))
                    job.update(text=line[6:].strip(), done=next((v for k, v in marks if line[6:].startswith(k)), job['done']))
                elif m:
                    job.update(text='Training, step %s of %s' % m.groups(), done=0.15 + 0.75 * int(m[1]) / int(m[2]))
            ok = proc.wait() == 0
            job.update(ok=ok, done=1.0 if ok else job['done'],
                       text=last.replace('RESULT ', '') if ok else 'Training stopped: ' + last[-200:], running=False)
        threading.Thread(target=watch, daemon=True).start()

    def follow(self):
        """Progress of the running identification and training, twice a second."""
        if not self.run_bar.isHidden():
            from . import methods
            p = methods.PROGRESS
            self.run_bar.setValue(int(100 * p['done']))
            self.run_text.setText('%s · %d s' % (p['text'] or 'Starting', time.time() - self.run_started))
        if not self.job_bar.isHidden() or self.job['running']:
            self.job_text.setText(self.job['text'])
            self.job_bar.setValue(int(100 * self.job['done']))
            if not self.job['running']:
                self.job_bar.hide(); self.improve_btn.setEnabled(True)
                self.fill_methods()

    def share(self):
        from . import share
        name = self.method.currentData()
        try:
            summary = share.summary(name)
        except Exception as e:
            self.fail(str(e))
            return
        if not self.confirm(summary + '\n\nSend it now?'):
            self.say('Nothing was sent.')
            return
        self.say('Uploading…')
        self.work(lambda: share.share(name), lambda r: self.say('Sent for approval: %s' % r))

    # ---- flights ----
    def list_flights(self, then=None):
        def done(found):
            self.flights = found
            for f in found:
                for n in f['marked']:
                    self.add_crop(n)
            here = os.path.normcase(os.path.abspath(self.path_in['ortho'].text() or '.'))
            self.at = next((i for i, f in enumerate(found) if os.path.normcase(os.path.abspath(f['path'])) == here), -1)
            self.paint_flights()
            if not found:
                self.say('No orthomosaics in %s. Choose a picture folder.' % self.config.DATA)
            if then:
                then()
        self.work(self.flights_mod.flight_list, done)

    def paint_flights(self):
        box = self.flight_box
        box.clear()
        for i, f in enumerate(self.flights):
            text = '%d. %s  %s' % (i + 1, f['date'], f['name'])
            if f['marked']:
                text = '✓ %s\n%s: %s' % (text, 'copied, please check' if f['tocheck'] else 'your marks', ', '.join(f['marked']))
            item = QListWidgetItem(text)
            if f['marked']:
                item.setForeground(QColor('#9a7400' if f['tocheck'] else '#1b7a2f'))
            item.setToolTip(f['path'])
            box.addItem(item)
        if 0 <= self.at < len(self.flights):
            box.setCurrentRow(self.at)
        self.accept_btn.setVisible(0 <= self.at < len(self.flights) and self.flights[self.at]['tocheck'])

    def next_check(self):
        n = next((i for i, f in enumerate(self.flights) if i > self.at and f['tocheck']),
                 next((i for i, f in enumerate(self.flights) if f['tocheck']), -1))
        if n >= 0:
            self.go(n)
        else:
            self.say('Nothing left to check.')

    def accept(self):
        self.push()
        for s in self.S['fields'] + self.S['plots']:
            if s.get('attrs', {}).get('copied'):
                s['attrs']['checked'] = 'yes'
                del s['attrs']['copied']
        self.save_now()
        self.refresh()
        self.list_flights(lambda: self.say('Accepted. This flight now has a green tick.'))

    def go(self, i):
        if self.busy or not 0 <= i < len(self.flights):
            return
        f = self.flights[i]
        dsm, dtm = self.flights_mod.height_files(f['path'])
        self.save_now()
        self.path_in['ortho'].setText(f['path']); self.path_in['dsm'].setText(dsm); self.path_in['dtm'].setText(dtm)
        self.sowing_in.setText('')
        self.say('Opening flight %d of %d…' % (i + 1, len(self.flights)))

        def opened():
            def listed():
                marks = [s for k in ('fields', 'plots') for s in self.S[k] if s.get('crop')]
                if not self.S.get('brought') and not marks:
                    self.say('Looking for your marks on other photos of this field…')
                    self.bring_marks()
                else:
                    self.after_go(f)
            self.list_flights(listed)
        self.load_picture(opened)

    def after_go(self, f):
        self.say('Flight %d of %d, %s. Draw a block, then choose its crop.' % (self.at + 1, len(self.flights), f['date']))
        self.sec['fields'].head.setChecked(True)

    def bring_marks(self):
        if self.need_image():
            return
        self.save_now()
        path = self.P.ortho
        self.say('Matching with your marked photos…')

        def done(r):
            def shown():
                self.list_flights(lambda: self.say(
                    '%d blocks copied from your marks of %s. Please check them (yellow tick).' % (r['added'], ', '.join(r['sources']))
                    if r['added'] else 'No marks to copy here: mark this photo yourself.'))
                self.sec['fields'].head.setChecked(True)
            if r['added']:
                self.P = None                # the marks were written to disk: do not save over them
                self.load_picture(shown)
            else:
                shown()
        self.work(lambda: self.copymarks.bring(path), done, lambda e: self.fail('Could not copy marks: ' + e))

    def copy_marks(self):
        if self.need_image():
            return
        self.save_now()
        path = self.P.ortho
        self.say('Matching the other flights of this field… this can take several minutes.')

        def done(r):
            self.list_flights(lambda: self.say('Copied to %d flights. Left alone: %d. Not matched: %d. Please check each copy.'
                                               % (len(r['copied']), len(r['kept']), len(r['failed']))))
        self.work(lambda: self.copymarks.copy_from(path), done)

    def closeEvent(self, e):
        if self.job['running']:
            if not self.confirm('A model is still training. Stop it and close?'):
                e.ignore()
                return
            self.proc.kill()
        if self.busy:
            self.say('Please wait for the running step to finish, then close.')
            e.ignore()
            return
        self.save_now()
        super().closeEvent(e)


def create(argv=None):
    ap = argparse.ArgumentParser(prog='field_crop_mapper.desktop')
    ap.add_argument('--data', help='folder with orthomosaic GeoTIFFs')
    ap.add_argument('--work', default=os.environ.get('FCM_WORK', 'workspace'))
    a = ap.parse_args(argv)
    os.environ['FCM_WORK'] = os.path.abspath(a.work)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    qt = QApplication.instance() or QApplication(sys.argv[:1])
    qt.setStyle('Fusion')
    qt.setStyleSheet(STYLE)
    saved = QSettings(os.path.join(os.path.abspath(a.work), 'settings.ini'), QSettings.IniFormat).value('data', '')
    default = os.environ.get('FCM_DATA', 'data')
    data = a.data or (saved if saved and os.path.isdir(saved) else default)
    os.environ['FCM_DATA'] = os.path.abspath(data)
    return qt, App()


def main(argv=None):
    qt, w = create(argv)

    def crashed(kind, value, tb):
        traceback.print_exception(kind, value, tb)
        QMessageBox.warning(w, 'Field Crop Mapper', '%s: %s' % (kind.__name__, value))
    sys.excepthook = crashed
    w.resize(1500, 950)
    w.showMaximized()
    w.list_flights(w.open_last)
    sys.exit(qt.exec_())


if __name__ == '__main__':
    main()
