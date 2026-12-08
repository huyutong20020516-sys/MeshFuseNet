import numpy as np


def save_preview(path, vertices, faces):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LightSource
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
    center = (minimum + maximum) / 2
    span = maximum - minimum
    span = np.maximum(span, span.max() * 0.03) * 1.06
    colors = {"background": "#17222c", "surface": "#f4eadb", "text": "#f5f2ed"}
    figure = Figure(figsize=(9.2, 4.3), facecolor=colors["background"])
    FigureCanvasAgg(figure)
    faces_xyz = vertices[faces]
    views = (("Overview", 84, -90), ("Oblique view", 42, -56))
    for index, (title, elevation, azimuth) in enumerate(views, 1):
        axes = figure.add_subplot(1, 2, index, projection="3d", proj_type="ortho", facecolor=colors["background"])
        surface = Poly3DCollection(faces_xyz, facecolors=colors["surface"], shade=True,
                                   lightsource=LightSource(azdeg=305, altdeg=45))
        surface.set_edgecolor("none")
        axes.add_collection3d(surface)
        axes.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
        axes.set_ylim(center[1] - span[1] / 2, center[1] + span[1] / 2)
        axes.set_zlim(center[2] - span[2] / 2, center[2] + span[2] / 2)
        axes.set_box_aspect(tuple(span), zoom=1.12)
        axes.view_init(elev=elevation, azim=azimuth)
        axes.set_axis_off()
        axes.text2D(0.5, 0.96, title, ha="center", va="center", transform=axes.transAxes,
                    weight="semibold", fontsize=13, color=colors["text"])
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.97, wspace=0.01)
    figure.savefig(path, dpi=150, facecolor=figure.get_facecolor())
