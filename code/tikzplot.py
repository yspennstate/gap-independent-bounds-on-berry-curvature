"""Very small TikZ line-plot writer: data coordinates in, one tikzpicture out."""
import math

COL = {"static": "blue!70!black", "pulse": "red!75!black", "grey": "black!55",
       "black": "black", "green": "green!45!black", "orange": "orange!85!black",
       "violet": "violet!90!black"}


def num(v):
    if v == 0:
        return "0"
    if abs(v) >= 1000 and v == int(v):
        e = int(round(math.log10(abs(v))))
        if 10 ** e == v:
            return "10^{%d}" % e
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.3f" % v).rstrip("0").rstrip(".")


class Plot:
    def __init__(self, xlim, ylim, w=11.0, h=5.6, xlog=False, ylog=False,
                 xlabel="", ylabel="", xticks=None, yticks=None, xticklabels=None):
        self.xlim, self.ylim, self.w, self.h = xlim, ylim, w, h
        self.xlog, self.ylog = xlog, ylog
        self.body, self.leg = [], []
        self.xlabel, self.ylabel = xlabel, ylabel
        self.xticks, self.yticks, self.xticklabels = xticks or [], yticks or [], xticklabels

    def X(self, x):
        a, b = self.xlim
        if self.xlog:
            a, b, x = math.log(a), math.log(b), math.log(x)
        return self.w * (x - a) / (b - a)

    def Y(self, y):
        a, b = self.ylim
        if self.ylog:
            a, b, y = math.log(a), math.log(b), math.log(max(y, 1e-300))
        return self.h * (y - a) / (b - a)

    def pt(self, x, y):
        return "(%.3f,%.3f)" % (self.X(x), min(max(self.Y(y), -0.5), self.h + 0.5))

    def line(self, xs, ys, color="black", style="thick", label=None):
        pts = " -- ".join(self.pt(x, y) for x, y in zip(xs, ys))
        self.body.append(r"\draw[%s,%s] %s;" % (style, COL.get(color, color), pts))
        if label:
            self.leg.append((COL.get(color, color), style, label, "line"))

    def dots(self, xs, ys, color="black", r=1.5, label=None):
        for x, y in zip(xs, ys):
            self.body.append(r"\fill[%s] %s circle (%.1fpt);" % (COL.get(color, color), self.pt(x, y), r))
        if label:
            self.leg.append((COL.get(color, color), "", label, "dot"))

    def bars(self, xs, ys, width, color="grey", label=None):
        for x, y in zip(xs, ys):
            self.body.append(r"\fill[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (
                COL.get(color, color), self.X(x - width / 2), self.Y(self.ylim[0]),
                self.X(x + width / 2), self.Y(y)))
        if label:
            self.leg.append((COL.get(color, color), "", label, "bar"))

    def vline(self, x, color="grey", style="dashed"):
        self.body.append(r"\draw[%s,%s] (%.3f,0) -- (%.3f,%.3f);" % (style, COL.get(color, color), self.X(x), self.X(x), self.h))

    def text(self, x, y, s, anchor="west"):
        self.body.append(r"\node[anchor=%s] at %s {%s};" % (anchor, self.pt(x, y), s))

    def render(self, legend_at="nw"):
        o = [r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\footnotesize}]",
             r"\begin{scope}", r"\clip (-0.02,-0.02) rectangle (%.3f,%.3f);" % (self.w + 0.02, self.h + 0.08)]
        o += self.body
        o.append(r"\end{scope}")
        o.append(r"\draw (0,0) rectangle (%.3f,%.3f);" % (self.w, self.h))
        for i, x in enumerate(self.xticks):
            lab = self.xticklabels[i] if self.xticklabels else "$%s$" % num(x)
            o.append(r"\draw (%.3f,0) -- (%.3f,-0.08) node[below] {%s};" % (self.X(x), self.X(x), lab))
        for y in self.yticks:
            o.append(r"\draw (0,%.3f) -- (-0.08,%.3f) node[left] {$%s$};" % (self.Y(y), self.Y(y), num(y)))
        o.append(r"\node[below] at (%.3f,-0.55) {%s};" % (self.w / 2, self.xlabel))
        o.append(r"\node[rotate=90,above] at (-1.0,%.3f) {%s};" % (self.h / 2, self.ylabel))
        if self.leg:
            if isinstance(legend_at, tuple):
                x0, y0 = legend_at
            else:
                x0 = 0.25 if "w" in legend_at else self.w - 4.3
                y0 = self.h - 0.3 if "n" in legend_at else 0.35 + 0.42 * (len(self.leg) - 1)
            for k, (c, st, lab, kind) in enumerate(self.leg):
                y = y0 - 0.42 * k
                if kind == "line":
                    o.append(r"\draw[%s,%s] (%.3f,%.3f) -- (%.3f,%.3f);" % (st, c, x0, y, x0 + 0.6, y))
                elif kind == "dot":
                    o.append(r"\fill[%s] (%.3f,%.3f) circle (1.7pt);" % (c, x0 + 0.3, y))
                else:
                    o.append(r"\fill[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (c, x0 + 0.15, y - 0.1, x0 + 0.45, y + 0.1))
                o.append(r"\node[anchor=west] at (%.3f,%.3f) {%s};" % (x0 + 0.65, y, lab))
        o.append(r"\end{tikzpicture}")
        return "\n".join(o) + "\n"
