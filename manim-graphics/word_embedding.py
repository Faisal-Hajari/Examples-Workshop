from manim import *
import numpy as np

class WordEmbeddingAnalogy(ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=68 * DEGREES, theta=-65 * DEGREES, zoom=1.05)
        self.camera.background_color = "#080808"

        KING_C       = "#5B9BD5"
        MAN_C        = "#9ECAE8"
        WOMAN_C      = "#E8826A"
        DIFF_C       = "#E8D44D"
        QUEEN_DARK_C = "#7B3A20"

        axes = ThreeDAxes(
            x_range=[-4, 4, 1], y_range=[-4, 4, 1], z_range=[0, 4, 1],
            x_length=8, y_length=8, z_length=4,
            axis_config={"color": WHITE, "stroke_width": 1.5},
        )

        grid = NumberPlane(
            x_range=[-4, 4, 1], y_range=[-4, 4, 1],
            x_length=8, y_length=8,
            background_line_style={
                "stroke_color": WHITE, "stroke_width": 0.8, "stroke_opacity": 0.25,
            },
            axis_config={"stroke_opacity": 0},
            faded_line_ratio=0,
        )

        # Word vectors in 3D (x, y, z)
        king  = np.array([-1.5,  0.5, 3.0])
        man   = np.array([ 2.5,  1.0, 2.7])
        woman = np.array([ 3.0, -0.3, 1.4])
        queen = np.array([-2.0, -1.8, 1.4])
        queen_approx = king + woman - man   # the geometric prediction

        # Faded approximation arrow
        qa = Arrow3D(ORIGIN, queen_approx, color=QUEEN_DARK_C)
        qa.set_opacity(0.55)

        # Difference arrows (gender vector) — parallel by construction
        diff1 = Arrow3D(king, queen_approx, color=DIFF_C)
        diff2 = Arrow3D(man,  woman,        color=DIFF_C)

        self.add(
            axes, grid,
            Arrow3D(ORIGIN, king,  color=KING_C),
            Arrow3D(ORIGIN, man,   color=MAN_C),
            Arrow3D(ORIGIN, woman, color=WOMAN_C),
            Arrow3D(ORIGIN, queen, color=WOMAN_C),
            qa, diff1, diff2,
        )

        # Labels — fixed-orientation so they always face the camera
        def lbl(text, point, color, dx=0.0, dy=0.0, dz=0.0):
            m = Text(text, color=color, font_size=28, font="DejaVu Sans")
            m.move_to(axes.c2p(point[0] + dx, point[1] + dy, point[2] + dz))
            return m

        self.add_fixed_orientation_mobjects(
            lbl("E(king)",   king,         KING_C,       dx= 0.9, dz= 0.1),
            lbl("E(man)",    man,          MAN_C,        dx= 0.8, dz= 0.1),
            lbl("E(woman)",  woman,        WOMAN_C,      dx= 0.9, dz= 0.0),
            lbl("E(queen)",  queen,        WOMAN_C,      dx=-1.6, dz=-0.2),
            lbl("E(queen)",  queen_approx, QUEEN_DARK_C, dx=-1.0, dz= 0.3),
        )

        # Title equation — pinned to the top of the screen
        title = VGroup(
            Text("E(queen)", color=WOMAN_C, font_size=42, font="DejaVu Sans"),
            Text("≈",                        font_size=42, font="DejaVu Sans"),
            Text("E(king)",  color=KING_C,  font_size=42, font="DejaVu Sans"),
            Text("+",                        font_size=42, font="DejaVu Sans"),
            Text("E(woman)", color=WOMAN_C, font_size=42, font="DejaVu Sans"),
            Text("-",                        font_size=42, font="DejaVu Sans"),
            Text("E(man)",   color=MAN_C,   font_size=42, font="DejaVu Sans"),
        ).arrange(RIGHT, buff=0.2).to_edge(UP, buff=0.3)

        self.add_fixed_in_frame_mobjects(title)
