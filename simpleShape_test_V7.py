import math
import random
import numpy as np
from dataclasses import dataclass, field
from collections import deque
import os

from matplotlib.animation import FuncAnimation, FFMpegWriter

import matplotlib.pyplot as plt
import imageio_ffmpeg
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# ============================================================
# Control Panel
# ============================================================

#RANDOM_SEED = 4
RANDOM_SEED = random.randint(1, 100)

QUEUE_MODE = "FIFO_MODE"   # "FIFO_MODE" or "RANDOM_MODE"
DUPLICATE_PROBABILITY = 0
INITIAL_GROWTH_PROBABILITY = 1

NUMBER_OF_RETRIES = 1000
SHAPE_LIMIT = 20

UNIT_LENGTH = 10

#SCALING_CONSTANTS = np.arange(0, 10,2)
SCALING_CONSTANTS = [1, 2, 3]

num_shapes_plotted = 0

'''
ORIENTATIONS = [0, 
                #45, 
                90#, 
                ]
'''

ORIENTATIONS = angles = np.arange(0, 360, 45)
'''
ORIENTATIONS = [
    lambda: (15 * num_shapes_plotted) % 360,
]
'''
#ORIENTATIONS = [0]


SHAPE_STRINGS = ["square", 
                 "line", 
                 "triangle", 
                 "diamond", 
                 "bifurcation",
                 "bifurcation_flat",
                 "zigzag",
                 "half_circle",

                 ]

'''
ATTENTION: You need to deprecate the SHAPE_STRINGS if goign with SHAPE_WEIGHTS from now on
'''
SHAPE_WEIGHTS = {"square": 2, 
                 "line": 2, 
                 "triangle": 2, 
                 "diamond":0 , 
                 "bifurcation": 0,
                 "bifurcation_flat":0,
                 "zigzag": 0,
                 "half_circle": 1,

                 }



CURVE_SAMPLES = 32
CURVE_COLLISION_RADIUS_FACTOR = 0.55
curve_collision_objects = []


ANCHOR_OPTIONS = ["corner", "midpoint"]





PLOT_RESULT = True
FIGSIZE = (8, 8)


ACCENT_SHAPE_STRINGS = [
    "accent_square",
    "accent_open_bottom_square",
    "accent_triangle",
    "accent_angle",
    "accent_spindle_fork",
    "accent_branched_stalk",
    "accent_circle",
    "accent_circle_vertical_line",
    "accent_half_circle_on_stem",
    "accent_stem_right_foot",
    "accent_t_slant_right",
    "accent_inverted_v",
    "accent_circle_caret",
    "accent_vertical_zigzag",
    "accent_diagonal_square_cap",
]



ACCENT_SHAPE_SIZE = 0.05 * UNIT_LENGTH
ACCENT_UNIT_LENGTH = ACCENT_SHAPE_SIZE
RANDOM_ACCENT_SIZE = True 


ACCENT_RETRY_LIMIT = 100

ACCENT_DEFAULT_ORIENTATION = 0
ACCENT_USE_INHERITED_ORIENTATION_ON_RETRY = False
MAX_COMPOUND_ACCENT_PARTS = 5


# Other Effects
SCALE_UNIT_SIZE_BY_NUM_SHAPES = True
SCALE_UNIT_SIZE_BY_NUM_SHAPES_FACTOR = 1.00

# Animation related
SAVE_HISTORY = True
GRAPHS_PER_SECOND = 2
shape_history = []



# ============================================================
# CONTROL PANEL: VIDEO EXPORT
# ============================================================

SAVE_VIDEO = True
VIDEO_OUTPUT_PATH = "shape_growth_video.mp4"
SHAPES_PER_SECOND = 5

VIDEO_FIGSIZE = (8, 8)
VIDEO_DPI = 150
VIDEO_LINE_WIDTH = 1
VIDEO_NODE_SIZE = 8

VIDEO_FOLLOW_ALONG = True
VIDEO_MARGIN = 1.0

# ============================================================
# Lightweight Data Structures
# ============================================================

@dataclass
class Shape:
    shape_id: int
    shape_type: str
    nodes: list
    edges: list
    node_types: dict
    orientation: float = 0.0
    accent_anchor_nodes: list = field(default_factory=list)
    curve_collision_points: list = field(default_factory=list)
    curve_collision_radius: float = 0.0


# ============================================================
# Geometry Helpers
# ============================================================

EPS = 1e-9

def translateShape(shape, dx, dy):
    point_map = {}

    for node in shape.nodes:
        point_map[node] = rounded_point((node[0] + dx, node[1] + dy))

    new_nodes = [point_map[node] for node in shape.nodes]

    new_edges = []
    for edge in shape.edges:
        p1, p2 = edge
        new_edges.append(normalize_edge(point_map[p1], point_map[p2]))

    new_node_types = {
        point_map[node]: node_type
        for node, node_type in shape.node_types.items()
    }

    return Shape(
        shape_id=shape.shape_id,
        shape_type=shape.shape_type,
        nodes=new_nodes,
        edges=new_edges,
        node_types=new_node_types,
        orientation=shape.orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

#For use only with accent shapes right now
def getShapeCenter(shape):
    xs = [p[0] for p in shape.nodes]
    ys = [p[1] for p in shape.nodes]

    return rounded_point((
        (min(xs) + max(xs)) / 2.0,
        (min(ys) + max(ys)) / 2.0,
    ))



def get_centered_axis_aligned_square_corners(center_xy, side_length):
    cx, cy = rounded_point(center_xy)
    half = side_length / 2.0

    p0 = rounded_point((cx - half, cy - half))  # bottom-left
    p1 = rounded_point((cx - half, cy + half))  # top-left
    p2 = rounded_point((cx + half, cy + half))  # top-right
    p3 = rounded_point((cx + half, cy - half))  # bottom-right

    return p0, p1, p2, p3



def point_to_segment_distance(point, seg_a, seg_b):
    px, py = point
    ax, ay = seg_a
    bx, by = seg_b

    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay

    ab_len_sq = abx * abx + aby * aby

    if ab_len_sq < EPS:
        return distance(point, seg_a)

    t = (apx * abx + apy * aby) / ab_len_sq
    t = max(0.0, min(1.0, t))

    closest = (ax + t * abx, ay + t * aby)
    return distance(point, closest)


def segment_intersects_circle(seg_a, seg_b, circle_center, radius):
    return point_to_segment_distance(circle_center, seg_a, seg_b) <= radius + EPS


def polyline_edges_from_points(points):
    edges = []
    for i in range(len(points) - 1):
        edges.append(normalize_edge(points[i], points[i + 1]))
    return edges


def rounded_point(pt, ndigits=8):
    return (round(pt[0], ndigits), round(pt[1], ndigits))


def normalize_edge(p1, p2):
    p1 = rounded_point(p1)
    p2 = rounded_point(p2)
    return tuple(sorted((p1, p2)))


def add_points(a, b):
    return (a[0] + b[0], a[1] + b[1])


def subtract_points(a, b):
    return (a[0] - b[0], a[1] - b[1])


def scale_point(v, s):
    return (v[0] * s, v[1] * s)


def vector_from_angle_degrees(angle_deg):
    angle_rad = math.radians(angle_deg)
    return (math.cos(angle_rad), math.sin(angle_rad))


def perpendicular_left(v):
    return (-v[1], v[0])


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def almost_equal_points(a, b, tol=1e-8):
    return distance(a, b) <= tol


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def orientation(a, b, c):
    val = cross(subtract_points(b, a), subtract_points(c, a))
    if abs(val) < EPS:
        return 0
    return 1 if val > 0 else -1


def on_segment(a, b, p):
    return (
        min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS
        and abs(cross(subtract_points(b, a), subtract_points(p, a))) < EPS
    )


def segments_intersect(p1, p2, q1, q2):
    o1 = orientation(p1, p2, q1)
    o2 = orientation(p1, p2, q2)
    o3 = orientation(q1, q2, p1)
    o4 = orientation(q1, q2, p2)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, p2, q2):
        return True
    if o3 == 0 and on_segment(q1, q2, p1):
        return True
    if o4 == 0 and on_segment(q1, q2, p2):
        return True

    return False


def segment_intersection_allowed_only_at_anchor(seg1_p1, seg1_p2, seg2_p1, seg2_p2, anchor_point):
    """
    Returns True if the only contact between the segments is the shared endpoint at anchor_point.
    Returns False otherwise.
    """
    if not segments_intersect(seg1_p1, seg1_p2, seg2_p1, seg2_p2):
        return True

    anchor_point = rounded_point(anchor_point)
    seg1_p1 = rounded_point(seg1_p1)
    seg1_p2 = rounded_point(seg1_p2)
    seg2_p1 = rounded_point(seg2_p1)
    seg2_p2 = rounded_point(seg2_p2)

    common_points = set([seg1_p1, seg1_p2]).intersection(set([seg2_p1, seg2_p2]))

    # Allowed only if the sole shared point is exactly the anchor
    if common_points == {anchor_point}:
        return True

    return False


def rotate_vector(v, angle_deg):
    angle_rad = math.radians(angle_deg)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (
        v[0] * c - v[1] * s,
        v[0] * s + v[1] * c,
    )

# ============================================================
# Shape Constructors
# ============================================================

def makeZigZag(shape_id, popped_node, length, orientation, anchor_type):
    """
    Three connected line segments in a zig-zag.

    Example at orientation=0, length=1:
        (0,0)->(1,1)->(2,0)->(3,1)

    anchor_type:
        - "corner": popped_node is the first endpoint
        - "midpoint": popped_node is the midpoint of the first segment
    """
    popped_node = rounded_point(popped_node)

    forward_dir = vector_from_angle_degrees(orientation)
    perp_dir = perpendicular_left(forward_dir)

    step_forward = scale_point(forward_dir, length)
    step_up = scale_point(perp_dir, length)

    if anchor_type == "corner":
        p0 = popped_node
        p1 = add_points(add_points(p0, step_forward), step_up)
        p2 = add_points(add_points(p1, step_forward), scale_point(step_up, -1))
        p3 = add_points(add_points(p2, step_forward), step_up)

    elif anchor_type == "midpoint":
        # midpoint of first segment is popped_node
        first_seg_vec = add_points(step_forward, step_up)
        half_first = scale_point(first_seg_vec, 0.5)

        p0 = subtract_points(popped_node, half_first)
        p1 = add_points(popped_node, half_first)
        p2 = add_points(add_points(p1, step_forward), scale_point(step_up, -1))
        p3 = add_points(add_points(p2, step_forward), step_up)

    else:
        raise ValueError(f"Unsupported anchor_type for zigzag: {anchor_type}")

    m01 = scale_point(add_points(p0, p1), 0.5)
    m12 = scale_point(add_points(p1, p2), 0.5)
    m23 = scale_point(add_points(p2, p3), 0.5)

    nodes = [
        rounded_point(p0),
        rounded_point(p1),
        rounded_point(p2),
        rounded_point(p3),
        rounded_point(m01),
        rounded_point(m12),
        rounded_point(m23),
    ]

    node_types = {
        rounded_point(p0): "corner",
        rounded_point(p1): "corner",
        rounded_point(p2): "corner",
        rounded_point(p3): "corner",
        rounded_point(m01): "midpoint",
        rounded_point(m12): "midpoint",
        rounded_point(m23): "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),
        normalize_edge(p1, p2),
        normalize_edge(p2, p3),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="zigzag",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
    )

def makeDiamond(shape_id, popped_node, length, orientation, anchor_type):
    """
    Rhombus / diamond shape.

    anchor_type:
        - "corner": popped_node is one corner
        - "midpoint": popped_node is midpoint of one edge
    """
    popped_node = rounded_point(popped_node)

    u = vector_from_angle_degrees(orientation)
    u = scale_point(u, length)

    # second rhombus edge at 60 degrees from the first
    w = rotate_vector(u, 60)

    if anchor_type == "corner":
        p0 = popped_node
        p1 = add_points(p0, u)
        p3 = add_points(p0, w)
        p2 = add_points(p1, w)

    elif anchor_type == "midpoint":
        half_u = scale_point(u, 0.5)
        p0 = subtract_points(popped_node, half_u)
        p1 = add_points(popped_node, half_u)
        p3 = add_points(p0, w)
        p2 = add_points(p1, w)

    else:
        raise ValueError(f"Unsupported anchor_type for diamond: {anchor_type}")

    m01 = scale_point(add_points(p0, p1), 0.5)
    m12 = scale_point(add_points(p1, p2), 0.5)
    m23 = scale_point(add_points(p2, p3), 0.5)
    m30 = scale_point(add_points(p3, p0), 0.5)

    nodes = [
        rounded_point(p0),
        rounded_point(p1),
        rounded_point(p2),
        rounded_point(p3),
        rounded_point(m01),
        rounded_point(m12),
        rounded_point(m23),
        rounded_point(m30),
    ]

    node_types = {
        rounded_point(p0): "corner",
        rounded_point(p1): "corner",
        rounded_point(p2): "corner",
        rounded_point(p3): "corner",
        rounded_point(m01): "midpoint",
        rounded_point(m12): "midpoint",
        rounded_point(m23): "midpoint",
        rounded_point(m30): "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),
        normalize_edge(p1, p2),
        normalize_edge(p2, p3),
        normalize_edge(p3, p0),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="diamond",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
    )

def makeBifurcationFlat(shape_id, popped_node, length, orientation, anchor_type):
    """
    A stem that extends from the root, then splits into a flat crossbar.
    Visually like an upside-down capital T if orientation points "down".

    anchor_type:
        - "corner": popped_node is the root/base of the stem
        - "midpoint": accepted, but currently only changes the node label
    """
    popped_node = rounded_point(popped_node)

    root = popped_node

    stem_dir = vector_from_angle_degrees(orientation)
    stem_vec = scale_point(stem_dir, length)

    junction = add_points(root, stem_vec)

    perp_dir = perpendicular_left(vector_from_angle_degrees(orientation))
    half_bar = scale_point(perp_dir, length / 2.0)

    left_tip = subtract_points(junction, half_bar)
    right_tip = add_points(junction, half_bar)

    stem_mid = scale_point(add_points(root, junction), 0.5)
    left_mid = scale_point(add_points(junction, left_tip), 0.5)
    right_mid = scale_point(add_points(junction, right_tip), 0.5)

    nodes = [
        rounded_point(root),
        rounded_point(junction),
        rounded_point(left_tip),
        rounded_point(right_tip),
        rounded_point(stem_mid),
        rounded_point(left_mid),
        rounded_point(right_mid),
    ]

    root_type = "corner" if anchor_type == "corner" else "midpoint"

    node_types = {
        rounded_point(root): root_type,
        rounded_point(junction): "corner",
        rounded_point(left_tip): "corner",
        rounded_point(right_tip): "corner",
        rounded_point(stem_mid): "midpoint",
        rounded_point(left_mid): "midpoint",
        rounded_point(right_mid): "midpoint",
    }

    edges = [
        normalize_edge(root, junction),
        normalize_edge(junction, left_tip),
        normalize_edge(junction, right_tip),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="bifurcation_flat",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
    )

def makeBifurcation(shape_id, popped_node, length, orientation, anchor_type):
    """
    A single root point branching to two child points.

    anchor_type:
        - "corner": popped_node is the branch/root point
        - "midpoint": currently treated the same geometrically,
                      but the popped node is labeled as a midpoint
    """
    popped_node = rounded_point(popped_node)

    branch_angle = 30

    left_dir = vector_from_angle_degrees(orientation + branch_angle)
    right_dir = vector_from_angle_degrees(orientation - branch_angle)

    left_vec = scale_point(left_dir, length)
    right_vec = scale_point(right_dir, length)

    root = popped_node
    left_child = add_points(root, left_vec)
    right_child = add_points(root, right_vec)

    left_mid = scale_point(add_points(root, left_child), 0.5)
    right_mid = scale_point(add_points(root, right_child), 0.5)

    nodes = [
        rounded_point(root),
        rounded_point(left_child),
        rounded_point(right_child),
        rounded_point(left_mid),
        rounded_point(right_mid),
    ]

    root_type = "corner" if anchor_type == "corner" else "midpoint"

    node_types = {
        rounded_point(root): root_type,
        rounded_point(left_child): "corner",
        rounded_point(right_child): "corner",
        rounded_point(left_mid): "midpoint",
        rounded_point(right_mid): "midpoint",
    }

    edges = [
        normalize_edge(root, left_child),
        normalize_edge(root, right_child),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="bifurcation",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
    )

def makeTriangle(shape_id, popped_node, length, orientation, anchor_type):
    """
    Equilateral triangle.

    anchor_type:
        - "corner": popped_node is one corner
        - "midpoint": popped_node is midpoint of the base
    """
    popped_node = rounded_point(popped_node)

    u = vector_from_angle_degrees(orientation)
    u = scale_point(u, length)

    if anchor_type == "corner":
        p0 = popped_node
        p1 = add_points(p0, u)
        p2 = add_points(p0, rotate_vector(u, 60))

    elif anchor_type == "midpoint":
        half_u = scale_point(u, 0.5)
        p0 = subtract_points(popped_node, half_u)
        p1 = add_points(popped_node, half_u)

        height = math.sqrt(3) * length / 2.0
        v = perpendicular_left(vector_from_angle_degrees(orientation))
        v = scale_point(v, height)
        p2 = add_points(popped_node, v)

    else:
        raise ValueError(f"Unsupported anchor_type for triangle: {anchor_type}")

    m01 = scale_point(add_points(p0, p1), 0.5)
    m12 = scale_point(add_points(p1, p2), 0.5)
    m20 = scale_point(add_points(p2, p0), 0.5)

    nodes = [
        rounded_point(p0),
        rounded_point(p1),
        rounded_point(p2),
        rounded_point(m01),
        rounded_point(m12),
        rounded_point(m20),
    ]

    node_types = {
        rounded_point(p0): "corner",
        rounded_point(p1): "corner",
        rounded_point(p2): "corner",
        rounded_point(m01): "midpoint",
        rounded_point(m12): "midpoint",
        rounded_point(m20): "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),
        normalize_edge(p1, p2),
        normalize_edge(p2, p0),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="triangle",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
    )


def makeSquare(shape_id, popped_node, length, orientation, anchor_type):
    """
    anchor_type:
        - "corner": popped_node is one corner of the square
        - "midpoint": popped_node is midpoint of one side of the square
    """
    popped_node = rounded_point(popped_node)

    u_unit = vector_from_angle_degrees(orientation)
    v_unit = perpendicular_left(u_unit)

    u = scale_point(u_unit, length)
    v = scale_point(v_unit, length)

    if anchor_type == "corner":
        p0 = popped_node
        p1 = add_points(p0, u)
        p2 = add_points(p1, v)
        p3 = add_points(p0, v)

        nodes = [p0, p1, p2, p3]
        node_types = {
            rounded_point(p0): "corner",
            rounded_point(p1): "corner",
            rounded_point(p2): "corner",
            rounded_point(p3): "corner",
        }

    elif anchor_type == "midpoint":
        half_u = scale_point(u, 0.5)
        p0 = subtract_points(popped_node, half_u)
        p1 = add_points(popped_node, half_u)
        p2 = add_points(p1, v)
        p3 = add_points(p0, v)

        m_bottom = popped_node
        m_top = scale_point(add_points(p2, p3), 0.5)

        nodes = [p0, p1, p2, p3, m_bottom, m_top]
        node_types = {
            rounded_point(p0): "corner",
            rounded_point(p1): "corner",
            rounded_point(p2): "corner",
            rounded_point(p3): "corner",
            rounded_point(m_bottom): "midpoint",
            rounded_point(m_top): "midpoint",
        }

    else:
        raise ValueError(f"Unsupported anchor_type for square: {anchor_type}")

    nodes = [rounded_point(n) for n in nodes]

    corner_cycle = nodes[:4]
    edges = [
        normalize_edge(corner_cycle[0], corner_cycle[1]),
        normalize_edge(corner_cycle[1], corner_cycle[2]),
        normalize_edge(corner_cycle[2], corner_cycle[3]),
        normalize_edge(corner_cycle[3], corner_cycle[0]),
    ]

    center = (
        (corner_cycle[0][0] + corner_cycle[2][0]) / 2.0,
        (corner_cycle[0][1] + corner_cycle[2][1]) / 2.0,
    )
    center = rounded_point(center)

    # Additional accent anchors to either side of center along the square's local u-axis.
    # Offset is 1/4 of side length from the center.
    side_offset = length / 5.0
    left_of_center = subtract_points(center, scale_point(u_unit, side_offset))
    right_of_center = add_points(center, scale_point(u_unit, side_offset))

    left_of_center = rounded_point(left_of_center)
    right_of_center = rounded_point(right_of_center)

    accent_anchor_nodes = [
        {"point": center, "orientation": orientation},
        {"point": left_of_center, "orientation": orientation},
        {"point": right_of_center, "orientation": orientation},
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="square",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        accent_anchor_nodes=accent_anchor_nodes,
    )

def makeLine(shape_id, popped_node, length, orientation, anchor_type):
    """
    anchor_type:
        - "corner": interpret popped_node as one endpoint
        - "midpoint": interpret popped_node as midpoint of the line
    """
    popped_node = rounded_point(popped_node)
    u = vector_from_angle_degrees(orientation)
    u = scale_point(u, length)

    if anchor_type == "corner":
        p0 = popped_node
        p1 = add_points(p0, u)
        midpoint = scale_point(add_points(p0, p1), 0.5)

        nodes = [p0, p1, midpoint]
        node_types = {
            rounded_point(p0): "corner",
            rounded_point(p1): "corner",
            rounded_point(midpoint): "midpoint",
        }

        edge = normalize_edge(p0, p1)

    elif anchor_type == "midpoint":
        half_u = scale_point(u, 0.5)
        p0 = subtract_points(popped_node, half_u)
        p1 = add_points(popped_node, half_u)

        nodes = [p0, p1, popped_node]
        node_types = {
            rounded_point(p0): "corner",
            rounded_point(p1): "corner",
            rounded_point(popped_node): "midpoint",
        }

        edge = normalize_edge(p0, p1)

    else:
        raise ValueError(f"Unsupported anchor_type for line: {anchor_type}")

    nodes = [rounded_point(n) for n in nodes]
    edge = normalize_edge(edge[0], edge[1])

    return Shape(
        shape_id=shape_id,
        shape_type="line",
        nodes=nodes,
        edges=[edge],
        node_types=node_types,
    )

def makeHalfCircle(shape_id, popped_node, length, orientation, anchor_type):
    """
    Half-circle represented as:
    - plotted polyline edges
    - collision circles sampled along the arc

    Parameters:
        length = diameter
        orientation = direction from left endpoint to right endpoint
    """

    popped_node = rounded_point(popped_node)

    diameter = length
    radius = diameter / 2.0

    base_dir = vector_from_angle_degrees(orientation)
    perp_dir = perpendicular_left(base_dir)

    if anchor_type == "corner":
        left_endpoint = popped_node
        right_endpoint = add_points(left_endpoint, scale_point(base_dir, diameter))
        center = scale_point(add_points(left_endpoint, right_endpoint), 0.5)

    elif anchor_type == "midpoint":
        # popped node is the top point of the arc
        center = subtract_points(popped_node, scale_point(perp_dir, radius))
        left_endpoint = subtract_points(center, scale_point(base_dir, radius))
        right_endpoint = add_points(center, scale_point(base_dir, radius))

    else:
        raise ValueError(f"Unsupported anchor_type for half_circle: {anchor_type}")

    # Parameterize upper half relative to base_dir / perp_dir
    sampled_points = []
    for i in range(CURVE_SAMPLES + 1):
        t = math.pi * (i / CURVE_SAMPLES)   # 0 to pi

        # local semicircle from left endpoint to right endpoint above the diameter
        x_local = -math.cos(t) * radius
        y_local = math.sin(t) * radius

        point = add_points(
            center,
            add_points(
                scale_point(base_dir, x_local),
                scale_point(perp_dir, y_local),
            )
        )
        sampled_points.append(rounded_point(point))

    edges = polyline_edges_from_points(sampled_points)

    # Nodes:
    # corners = arc endpoints
    # midpoint = topmost point on the arc
    top_point = add_points(center, scale_point(perp_dir, radius))
    top_point = rounded_point(top_point)

    nodes = [
        rounded_point(left_endpoint),
        rounded_point(right_endpoint),
        top_point,
    ]

    node_types = {
        rounded_point(left_endpoint): "corner",
        rounded_point(right_endpoint): "corner",
        top_point: "midpoint",
    }

    # collision circles along sampled arc points
    if len(sampled_points) >= 2:
        spacing = distance(sampled_points[0], sampled_points[1])
    else:
        spacing = radius

    collision_radius = spacing * CURVE_COLLISION_RADIUS_FACTOR

    return Shape(
        shape_id=shape_id,
        shape_type="half_circle",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        curve_collision_points=sampled_points,
        curve_collision_radius=collision_radius,
    )

def makeAccentSquare(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy
    half = side_length / 2.0

    p0, p1, p2, p3 = get_centered_axis_aligned_square_corners(center_xy, side_length)

    top_mid = rounded_point((cx, cy + half))
    right_mid = rounded_point((cx + half, cy))
    bottom_mid = rounded_point((cx, cy - half))
    left_mid = rounded_point((cx - half, cy))
    center_point = rounded_point((cx, cy))

    nodes = [
        p0, p1, p2, p3,
        top_mid, right_mid, bottom_mid, left_mid,
        center_point,
    ]

    node_types = {
        p0: "corner",
        p1: "corner",
        p2: "corner",
        p3: "corner",
        top_mid: "midpoint",
        right_mid: "midpoint",
        bottom_mid: "midpoint",
        left_mid: "midpoint",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),
        normalize_edge(p1, p2),
        normalize_edge(p2, p3),
        normalize_edge(p3, p0),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_square",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )


def makeAccentOpenBottomSquare(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy
    half = side_length / 2.0

    p0, p1, p2, p3 = get_centered_axis_aligned_square_corners(center_xy, side_length)
    # p0 = bottom-left
    # p1 = top-left
    # p2 = top-right
    # p3 = bottom-right

    top_mid = rounded_point((cx, cy + half))
    right_mid = rounded_point((cx + half, cy))
    bottom_mid = rounded_point((cx, cy - half))
    left_mid = rounded_point((cx - half, cy))
    center_point = rounded_point((cx, cy))

    nodes = [
        p0, p1, p2, p3,
        top_mid, right_mid, bottom_mid, left_mid,
        center_point,
    ]

    node_types = {
        p0: "corner",
        p1: "corner",
        p2: "corner",
        p3: "corner",
        top_mid: "midpoint",
        right_mid: "midpoint",
        bottom_mid: "midpoint",
        left_mid: "midpoint",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),  # left
        normalize_edge(p1, p2),  # top
        normalize_edge(p2, p3),  # right
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_open_bottom_square",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentTriangle(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = math.sqrt(3) * side_length / 2.0

    # centroid-centered equilateral triangle
    # centroid lies 2/3 of the way from a vertex down to opposite side
    p_top = rounded_point((cx, cy + (2.0 / 3.0) * h))
    p_bl  = rounded_point((cx - side_length / 2.0, cy - (1.0 / 3.0) * h))
    p_br  = rounded_point((cx + side_length / 2.0, cy - (1.0 / 3.0) * h))

    m_top_base = rounded_point(((p_bl[0] + p_br[0]) / 2.0, (p_bl[1] + p_br[1]) / 2.0))
    m_left = rounded_point(((p_top[0] + p_bl[0]) / 2.0, (p_top[1] + p_bl[1]) / 2.0))
    m_right = rounded_point(((p_top[0] + p_br[0]) / 2.0, (p_top[1] + p_br[1]) / 2.0))
    center_point = rounded_point((cx, cy))

    nodes = [
        p_top, p_bl, p_br,
        m_top_base, m_left, m_right,
        center_point,
    ]

    node_types = {
        p_top: "corner",
        p_bl: "corner",
        p_br: "corner",
        m_top_base: "midpoint",
        m_left: "midpoint",
        m_right: "midpoint",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(p_top, p_bl),
        normalize_edge(p_bl, p_br),
        normalize_edge(p_br, p_top),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_triangle",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentAngle(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy
    half = side_length / 2.0

    # These correspond to your 3x3 reference pattern, but centered.
    p0 = rounded_point((cx - half, cy - half))  # bottom-left
    p1 = rounded_point((cx - half, cy + half))  # top-left
    p2 = rounded_point((cx + half, cy - half))  # bottom-right
    p3 = rounded_point((cx + half, cy + half))  # top-right

    center_point = rounded_point((cx, cy))
    left_mid = rounded_point((cx - half, cy))
    right_mid = rounded_point((cx + half, cy))
    diag_mid = rounded_point(((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0))

    nodes = [
        p0, p1, p2, p3,
        left_mid, right_mid, diag_mid,
        center_point,
    ]

    node_types = {
        p0: "corner",
        p1: "corner",
        p2: "corner",
        p3: "corner",
        left_mid: "midpoint",
        right_mid: "midpoint",
        diag_mid: "midpoint",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),  # left vertical
        normalize_edge(p1, p2),  # diagonal
        normalize_edge(p2, p3),  # right vertical
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_angle",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentSpindleFork(shape_id, center_xy, side_length, orientation=0):
    """
    Straight-line approximation of the uploaded accent shape.

    Visual idea:
      - narrow middle
      - wider top and bottom shoulders
      - small forked tips at top and bottom

    Notes:
      - centered on center_xy
      - center point is included as a midpoint node so it can attach as an accent
      - orientation is accepted for interface consistency, but currently ignored
        if you are forcing accent shapes to orientation 0
    """
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    half_h = h / 2.0

    # Width controls
    waist_half_w = 0.18 * h
    shoulder_half_w = 0.32 * h
    fork_half_w = 0.22 * h

    # Vertical placement
    y_top = cy + half_h
    y_top_shoulder = cy + 0.28 * h
    y_bottom_shoulder = cy - 0.28 * h
    y_bottom = cy - half_h

    # Small fork depth
    fork_depth = 0.16 * h

    # Main body points
    top_left_shoulder = rounded_point((cx - shoulder_half_w, y_top_shoulder))
    top_right_shoulder = rounded_point((cx + shoulder_half_w, y_top_shoulder))

    waist_left = rounded_point((cx - waist_half_w, cy))
    waist_right = rounded_point((cx + waist_half_w, cy))

    bottom_left_shoulder = rounded_point((cx - shoulder_half_w, y_bottom_shoulder))
    bottom_right_shoulder = rounded_point((cx + shoulder_half_w, y_bottom_shoulder))

    # Top fork
    top_center = rounded_point((cx, y_top))
    top_left_tip = rounded_point((cx - fork_half_w, y_top - fork_depth))
    top_right_tip = rounded_point((cx + fork_half_w, y_top - fork_depth))

    # Bottom fork
    bottom_center = rounded_point((cx, y_bottom))
    bottom_left_tip = rounded_point((cx - fork_half_w, y_bottom + fork_depth))
    bottom_right_tip = rounded_point((cx + fork_half_w, y_bottom + fork_depth))

    center_point = rounded_point((cx, cy))

    # Midpoints on main body
    mid_top_left = rounded_point((
        (top_left_shoulder[0] + waist_left[0]) / 2.0,
        (top_left_shoulder[1] + waist_left[1]) / 2.0
    ))
    mid_top_right = rounded_point((
        (top_right_shoulder[0] + waist_right[0]) / 2.0,
        (top_right_shoulder[1] + waist_right[1]) / 2.0
    ))
    mid_bottom_left = rounded_point((
        (waist_left[0] + bottom_left_shoulder[0]) / 2.0,
        (waist_left[1] + bottom_left_shoulder[1]) / 2.0
    ))
    mid_bottom_right = rounded_point((
        (waist_right[0] + bottom_right_shoulder[0]) / 2.0,
        (waist_right[1] + bottom_right_shoulder[1]) / 2.0
    ))

    nodes = [
        top_center,
        top_left_tip,
        top_right_tip,
        top_left_shoulder,
        top_right_shoulder,
        waist_left,
        waist_right,
        bottom_left_shoulder,
        bottom_right_shoulder,
        bottom_center,
        bottom_left_tip,
        bottom_right_tip,
        mid_top_left,
        mid_top_right,
        mid_bottom_left,
        mid_bottom_right,
        center_point,
    ]

    node_types = {
        top_center: "corner",
        top_left_tip: "corner",
        top_right_tip: "corner",
        top_left_shoulder: "corner",
        top_right_shoulder: "corner",
        waist_left: "corner",
        waist_right: "corner",
        bottom_left_shoulder: "corner",
        bottom_right_shoulder: "corner",
        bottom_center: "corner",
        bottom_left_tip: "corner",
        bottom_right_tip: "corner",
        mid_top_left: "midpoint",
        mid_top_right: "midpoint",
        mid_bottom_left: "midpoint",
        mid_bottom_right: "midpoint",
        center_point: "midpoint",
    }

    edges = [
        # top fork
        normalize_edge(top_center, top_left_tip),
        normalize_edge(top_center, top_right_tip),

        # body
        normalize_edge(top_left_shoulder, waist_left),
        normalize_edge(top_right_shoulder, waist_right),
        normalize_edge(waist_left, bottom_left_shoulder),
        normalize_edge(waist_right, bottom_right_shoulder),

        # short top neck connections
        normalize_edge(top_center, top_left_shoulder),
        normalize_edge(top_center, top_right_shoulder),

        # short bottom neck connections
        normalize_edge(bottom_center, bottom_left_shoulder),
        normalize_edge(bottom_center, bottom_right_shoulder),

        # bottom fork
        normalize_edge(bottom_center, bottom_left_tip),
        normalize_edge(bottom_center, bottom_right_tip),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_spindle_fork",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentBranchedStalk(shape_id, center_xy, side_length, orientation=0):
    """
    Accent shape with:
    - one central vertical stalk
    - two branches near the top
    - two branches near the bottom

    Geometry:
    - total stalk length = side_length
    - upper branch junction is at 0.85 * length from the bottom
    - lower branch junction is at 0.85 * length from the top
      (equivalently 0.15 * length from the bottom)
    - branches leave the stalk at 45 degrees
    - center_xy is the attachment point / center of the shape

    Note:
    - orientation is accepted for interface consistency, but this version
      is built in the default vertical orientation.
    """

    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    half_h = h / 2.0

    # Main vertical stalk endpoints
    bottom = rounded_point((cx, cy - half_h))
    top = rounded_point((cx, cy + half_h))

    # Junction points along the stalk
    # 0.85 from bottom = near top
    upper_junction_y = cy - half_h + 0.85 * h
    # 0.85 from top = near bottom = 0.15 from bottom
    lower_junction_y = cy - half_h + 0.15 * h

    upper_junction = rounded_point((cx, upper_junction_y))
    lower_junction = rounded_point((cx, lower_junction_y))

    # Branch length
    branch_length = 0.18 * h

    # 45-degree branch offsets
    diag = branch_length / math.sqrt(2)

    # Upper branches: flare upward-left and upward-right
    upper_left_tip = rounded_point((cx - diag, upper_junction_y + diag))
    upper_right_tip = rounded_point((cx + diag, upper_junction_y + diag))

    # Lower branches: flare downward-left and downward-right
    lower_left_tip = rounded_point((cx - diag, lower_junction_y - diag))
    lower_right_tip = rounded_point((cx + diag, lower_junction_y - diag))

    # Helpful midpoint / attachment nodes
    center_point = rounded_point((cx, cy))
    upper_stalk_mid = rounded_point((cx, (upper_junction_y + cy + half_h) / 2.0))
    lower_stalk_mid = rounded_point((cx, (lower_junction_y + cy - half_h) / 2.0))
    mid_upper_left = rounded_point(((upper_junction[0] + upper_left_tip[0]) / 2.0,
                                    (upper_junction[1] + upper_left_tip[1]) / 2.0))
    mid_upper_right = rounded_point(((upper_junction[0] + upper_right_tip[0]) / 2.0,
                                     (upper_junction[1] + upper_right_tip[1]) / 2.0))
    mid_lower_left = rounded_point(((lower_junction[0] + lower_left_tip[0]) / 2.0,
                                    (lower_junction[1] + lower_left_tip[1]) / 2.0))
    mid_lower_right = rounded_point(((lower_junction[0] + lower_right_tip[0]) / 2.0,
                                     (lower_junction[1] + lower_right_tip[1]) / 2.0))

    nodes = [
        bottom,
        lower_junction,
        center_point,
        upper_junction,
        top,
        upper_left_tip,
        upper_right_tip,
        lower_left_tip,
        lower_right_tip,
        upper_stalk_mid,
        lower_stalk_mid,
        mid_upper_left,
        mid_upper_right,
        mid_lower_left,
        mid_lower_right,
    ]

    node_types = {
        bottom: "corner",
        lower_junction: "corner",
        center_point: "midpoint",
        upper_junction: "corner",
        top: "corner",
        upper_left_tip: "corner",
        upper_right_tip: "corner",
        lower_left_tip: "corner",
        lower_right_tip: "corner",
        upper_stalk_mid: "midpoint",
        lower_stalk_mid: "midpoint",
        mid_upper_left: "midpoint",
        mid_upper_right: "midpoint",
        mid_lower_left: "midpoint",
        mid_lower_right: "midpoint",
    }

    edges = [
        # central stalk
        normalize_edge(bottom, lower_junction),
        normalize_edge(lower_junction, upper_junction),
        normalize_edge(upper_junction, top),

        # upper branches
        normalize_edge(upper_junction, upper_left_tip),
        normalize_edge(upper_junction, upper_right_tip),

        # lower branches
        normalize_edge(lower_junction, lower_left_tip),
        normalize_edge(lower_junction, lower_right_tip),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_branched_stalk",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentCircle(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    radius = side_length / 2.0

    sampled_points = []
    for i in range(CURVE_SAMPLES):
        theta = 2.0 * math.pi * i / CURVE_SAMPLES
        p = rounded_point((
            cx + radius * math.cos(theta),
            cy + radius * math.sin(theta)
        ))
        sampled_points.append(p)

    edges = []
    for i in range(len(sampled_points)):
        edges.append(normalize_edge(sampled_points[i], sampled_points[(i + 1) % len(sampled_points)]))

    center_point = rounded_point((cx, cy))

    nodes = sampled_points + [center_point]

    node_types = {p: "corner" for p in sampled_points}
    node_types[center_point] = "midpoint"

    return Shape(
        shape_id=shape_id,
        shape_type="accent_circle",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentCircleVerticalLine(shape_id, center_xy, side_length, orientation=0):
    circle = makeAccentCircle(shape_id, center_xy, side_length, orientation)

    cx, cy = rounded_point(center_xy)
    radius = side_length / 2.0

    top = rounded_point((cx, cy + radius))
    bottom = rounded_point((cx, cy - radius))
    center_point = rounded_point((cx, cy))

    nodes = list(circle.nodes)
    node_types = dict(circle.node_types)
    edges = list(circle.edges)

    for p in [top, bottom, center_point]:
        if p not in nodes:
            nodes.append(p)

    node_types[top] = "corner"
    node_types[bottom] = "corner"
    node_types[center_point] = "midpoint"

    edges.append(normalize_edge(bottom, top))

    return Shape(
        shape_id=shape_id,
        shape_type="accent_circle_vertical_line",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentHalfCircleOnStem(shape_id, center_xy, side_length, orientation=0):
    """
    Half circle sitting on top of a vertical edge.

    Shape is centered around center_xy.
    Stem runs from bottom to circle base center.
    Half circle opens upward.
    """

    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    total_h = side_length
    radius = side_length * 0.25

    stem_bottom = rounded_point((cx, cy - total_h / 2.0))
    stem_top = rounded_point((cx, cy))
    arc_center = stem_top

    sampled_points = []
    for i in range(CURVE_SAMPLES + 1):
        theta = math.pi * i / CURVE_SAMPLES
        p = rounded_point((
            cx - radius * math.cos(theta),
            cy + radius * math.sin(theta)
        ))
        sampled_points.append(p)

    arc_edges = polyline_edges_from_points(sampled_points)

    left_arc_base = sampled_points[0]
    right_arc_base = sampled_points[-1]
    arc_top = rounded_point((cx, cy + radius))
    center_point = rounded_point((cx, cy))

    nodes = [
        stem_bottom,
        stem_top,
        left_arc_base,
        right_arc_base,
        arc_top,
        center_point,
    ] + sampled_points

    # remove duplicates while preserving order
    nodes = list(dict.fromkeys(nodes))

    node_types = {p: "corner" for p in nodes}
    node_types[center_point] = "midpoint"
    node_types[arc_top] = "midpoint"

    edges = [
        normalize_edge(stem_bottom, stem_top),
    ] + arc_edges

    return Shape(
        shape_id=shape_id,
        shape_type="accent_half_circle_on_stem",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentTSlantRight(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    half_h = h / 2.0
    half_top = 0.35 * h
    slant_len = 0.45 * h
    d = slant_len / math.sqrt(2)

    top_center = rounded_point((cx, cy + half_h))
    bottom = rounded_point((cx, cy - half_h))
    top_left = rounded_point((cx - half_top, cy + half_h))
    slant_tip = rounded_point((cx + d, cy + half_h - d))
    center_point = rounded_point((cx, cy))

    nodes = [top_left, top_center, slant_tip, bottom, center_point]
    node_types = {
        top_left: "corner",
        top_center: "corner",
        slant_tip: "corner",
        bottom: "corner",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(top_left, top_center),
        normalize_edge(top_center, slant_tip),
        normalize_edge(top_center, bottom),
    ]

    return Shape(shape_id, "accent_t_slant_right", nodes, edges, node_types, orientation)

def makeAccentStemRightFoot(shape_id, center_xy, side_length, orientation=0):
    """
    Vertical edge of length side_length.
    Extends 0.05 * side_length downward.
    Then horizontal edge flows rightward with length 0.5 * side_length.
    """

    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    extra_down = 0.05 * h
    foot_len = .5 * h

    vertical_top = rounded_point((cx, cy + h / 2.0))
    vertical_bottom = rounded_point((cx, cy - h / 2.0))
    lower_extension = rounded_point((cx, cy - h / 2.0 - extra_down))
    foot_right = rounded_point((cx + foot_len, cy - h / 2.0 - extra_down))

    center_point = rounded_point((cx, cy))
    vertical_mid = center_point
    foot_mid = rounded_point((
        (lower_extension[0] + foot_right[0]) / 2.0,
        (lower_extension[1] + foot_right[1]) / 2.0,
    ))

    nodes = [
        vertical_top,
        vertical_bottom,
        lower_extension,
        foot_right,
        vertical_mid,
        foot_mid,
    ]

    node_types = {
        vertical_top: "corner",
        vertical_bottom: "corner",
        lower_extension: "corner",
        foot_right: "corner",
        vertical_mid: "midpoint",
        foot_mid: "midpoint",
    }

    edges = [
        normalize_edge(vertical_top, vertical_bottom),
        normalize_edge(vertical_bottom, lower_extension),
        normalize_edge(lower_extension, foot_right),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_stem_right_foot",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentInvertedV(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    half_w = side_length / 2.0
    half_h = side_length / 2.0

    top = rounded_point((cx, cy + half_h))
    left = rounded_point((cx - half_w, cy - half_h))
    right = rounded_point((cx + half_w, cy - half_h))
    center_point = rounded_point((cx, cy))

    nodes = [top, left, right, center_point]
    node_types = {
        top: "corner",
        left: "corner",
        right: "corner",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(left, top),
        normalize_edge(top, right),
    ]

    return Shape(shape_id, "accent_inverted_v", nodes, edges, node_types, orientation)

def makeAccentCircleCaret(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    circle = makeAccentCircle(shape_id, center_xy, side_length, orientation)

    r = side_length / 2.0
    caret_h = 0.22 * side_length
    caret_w = 0.28 * side_length

    caret_left = rounded_point((cx - caret_w / 2.0, cy + r))
    caret_top = rounded_point((cx, cy + r + caret_h))
    caret_right = rounded_point((cx + caret_w / 2.0, cy + r))
    center_point = rounded_point((cx, cy))

    nodes = list(circle.nodes)
    edges = list(circle.edges)
    node_types = dict(circle.node_types)

    for p in [caret_left, caret_top, caret_right, center_point]:
        if p not in nodes:
            nodes.append(p)

    node_types[caret_left] = "corner"
    node_types[caret_top] = "corner"
    node_types[caret_right] = "corner"
    node_types[center_point] = "midpoint"

    edges.extend([
        normalize_edge(caret_left, caret_top),
        normalize_edge(caret_top, caret_right),
    ])

    return Shape(
        shape_id=shape_id,
        shape_type="accent_circle_caret",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentVerticalZigzag(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    half_h = h / 2.0
    amp = 0.22 * h

    p0 = rounded_point((cx, cy - half_h))
    p1 = rounded_point((cx + amp, cy - 0.25 * h))
    p2 = rounded_point((cx - amp, cy))
    p3 = rounded_point((cx + amp, cy + 0.25 * h))
    p4 = rounded_point((cx, cy + half_h))

    center_point = rounded_point((cx, cy))

    nodes = [p0, p1, p2, p3, p4, center_point]
    node_types = {
        p0: "corner",
        p1: "corner",
        p2: "corner",
        p3: "corner",
        p4: "corner",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(p0, p1),
        normalize_edge(p1, p2),
        normalize_edge(p2, p3),
        normalize_edge(p3, p4),
    ]

    return Shape(shape_id, "accent_vertical_zigzag", nodes, edges, node_types, orientation)


def makeAccentDiagonalSquareCap(shape_id, center_xy, side_length, orientation=0):
    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    h = side_length
    half = h / 2.0

    diag_start = rounded_point((cx - half, cy - half))
    cap_center = rounded_point((cx + 0.4 * h, cy + 0.4 * h))

    cap_size = 0.20 * h
    cap_half = cap_size / 2.0

    # diagonal stops at lower-left corner of cap instead of going all the way
    cap_bl = rounded_point((cap_center[0] - cap_half, cap_center[1] - cap_half))
    cap_tl = rounded_point((cap_center[0] - cap_half, cap_center[1] + cap_half))
    cap_tr = rounded_point((cap_center[0] + cap_half, cap_center[1] + cap_half))
    cap_br = rounded_point((cap_center[0] + cap_half, cap_center[1] - cap_half))

    center_point = rounded_point((cx, cy))

    nodes = [
        diag_start,
        cap_bl,
        cap_tl,
        cap_tr,
        cap_br,
        center_point,
    ]

    node_types = {
        diag_start: "corner",
        cap_bl: "corner",
        cap_tl: "corner",
        cap_tr: "corner",
        cap_br: "corner",
        center_point: "midpoint",
    }

    edges = [
        normalize_edge(diag_start, cap_bl),
        normalize_edge(cap_bl, cap_tl),
        normalize_edge(cap_tl, cap_tr),
        normalize_edge(cap_tr, cap_br),
        normalize_edge(cap_br, cap_bl),
    ]

    return Shape(
        shape_id=shape_id,
        shape_type="accent_diagonal_square_cap",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

def makeAccentShape(shape_string, shape_id, center_xy, side_length, orientation=0):
    if shape_string == "accent_square":
        return makeAccentSquare(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_open_bottom_square":
        return makeAccentOpenBottomSquare(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_triangle":
        return makeAccentTriangle(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_angle":
        return makeAccentAngle(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_spindle_fork":
        return makeAccentSpindleFork(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_branched_stalk":
        return makeAccentBranchedStalk(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_circle":
        return makeAccentCircle(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_circle_vertical_line":
        return makeAccentCircleVerticalLine(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_half_circle_on_stem":
        return makeAccentHalfCircleOnStem(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_stem_right_foot":
        return makeAccentStemRightFoot(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_t_slant_right":
        return makeAccentTSlantRight(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_inverted_v":
        return makeAccentInvertedV(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_circle_caret":
        return makeAccentCircleCaret(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_vertical_zigzag":
        return makeAccentVerticalZigzag(shape_id, center_xy, side_length, orientation)
    elif shape_string == "accent_diagonal_square_cap":
        return makeAccentDiagonalSquareCap(shape_id, center_xy, side_length, orientation)
    else:
        raise ValueError(f"Unknown accent shape_string: {shape_string}")

def getShapeBounds(shape):
    xs = [p[0] for p in shape.nodes]
    ys = [p[1] for p in shape.nodes]

    return min(xs), max(xs), min(ys), max(ys)


def makeCompoundAccent(
    shape_id,
    center_xy,
    prevAccent,
    newAccent,
    accent_unit_length,
    orientation=0,
):
    """
    Combines previous accent/compound with a new accent.

    Instead of nesting both around the same center every time, this places:
      - prevAccent to the left
      - newAccent immediately to the right of prevAccent
    Then recenters the whole merged shape on center_xy.
    """

    center_xy = rounded_point(center_xy)
    cx, cy = center_xy

    gap = 0.25 * accent_unit_length

    # Get current bounds
    prev_min_x, prev_max_x, prev_min_y, prev_max_y = getShapeBounds(prevAccent)
    new_min_x, new_max_x, new_min_y, new_max_y = getShapeBounds(newAccent)

    # Move newAccent so its left edge is just right of prevAccent's right edge
    dx_new = (prev_max_x + gap) - new_min_x
    dy_new = getShapeCenter(prevAccent)[1] - getShapeCenter(newAccent)[1]

    moved_prev = prevAccent
    moved_new = translateShape(newAccent, dx_new, dy_new)

    # Merge nodes/edges
    nodes = []
    node_types = {}

    for node in moved_prev.nodes:
        if node not in nodes:
            nodes.append(node)
        node_types[node] = moved_prev.node_types.get(node, "corner")

    for node in moved_new.nodes:
        if node not in nodes:
            nodes.append(node)
        node_types[node] = moved_new.node_types.get(node, "corner")

    edges = []

    for edge in moved_prev.edges:
        if edge not in edges:
            edges.append(edge)

    for edge in moved_new.edges:
        if edge not in edges:
            edges.append(edge)

    temp_shape = Shape(
        shape_id=shape_id,
        shape_type="compound_accent",
        nodes=nodes,
        edges=edges,
        node_types=node_types,
        orientation=orientation,
        accent_anchor_nodes=[],
        curve_collision_points=[],
        curve_collision_radius=0.0,
    )

    # Recenter entire compound on center_xy
    compound_center = getShapeCenter(temp_shape)

    dx = cx - compound_center[0]
    dy = cy - compound_center[1]

    recentered = translateShape(temp_shape, dx, dy)

    center_point = rounded_point((cx, cy))

    if center_point not in recentered.nodes:
        recentered.nodes.append(center_point)

    recentered.node_types[center_point] = "midpoint"
    recentered.shape_id = shape_id
    recentered.shape_type = "compound_accent"
    recentered.orientation = orientation

    return recentered

def makeShape(shape_string, shape_id, popped_node, length, orientation, anchor_type):
    if shape_string == "square":
        return makeSquare(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "line":
        return makeLine(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "triangle":
        return makeTriangle(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "diamond":
        return makeDiamond(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "bifurcation":
        return makeBifurcation(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "bifurcation_flat":
        return makeBifurcationFlat(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "half_circle":
        return makeHalfCircle(shape_id, popped_node, length, orientation, anchor_type)
    elif shape_string == "zigzag":
        return makeZigZag(shape_id, popped_node, length, orientation, anchor_type)
    else:
        raise ValueError(f"Unknown shape_string: {shape_string}")




# ============================================================
# Queue Helpers
# ============================================================

def pop_node(node_queue, queue_mode):
    if not node_queue:
        return None

    if queue_mode == "FIFO_MODE":
        return node_queue.popleft()

    if queue_mode == "RANDOM_MODE":
        idx = random.randrange(len(node_queue))
        chosen = node_queue[idx]
        del node_queue[idx]
        return chosen

    raise ValueError(f"Unknown QUEUE_MODE: {queue_mode}")


# ============================================================
# Collision Logic
# ============================================================

def collision_check(popped_node, proposed_shape, edges_graphed, curve_collision_objects):
    """
    A proposed shape collides if:
    - any proposed edge improperly intersects an existing straight edge
    - any proposed edge hits an existing curve collision circle
    """

    anchor = rounded_point(popped_node)

    for proposed_edge in proposed_shape.edges:
        p1, p2 = proposed_edge

        # Check against already graphed straight edges
        for existing_edge in edges_graphed:
            q1, q2 = existing_edge

            if not segment_intersection_allowed_only_at_anchor(p1, p2, q1, q2, anchor):
                return True

        # Check against existing curve circles
        for curve_obj in curve_collision_objects:
            radius = curve_obj["radius"]

            for circle_center in curve_obj["points"]:
                # allow touching only if the circle center is exactly the anchor
                if almost_equal_points(circle_center, anchor):
                    continue

                if segment_intersects_circle(p1, p2, circle_center, radius):
                    return True

    return False


# ============================================================
# Candidate / Retry Logic
# ============================================================

def choose_random_parameters():
    orientation_choice = random.choice(ORIENTATIONS)

    if callable(orientation_choice):
        orientation = orientation_choice()
    else:
        orientation = orientation_choice

    print(f"ORIENTATION: {orientation}")
    return {
        "orientation": orientation,
        "scale": random.choice(SCALING_CONSTANTS),
        "shape_string": choose_shape_string(),
        "anchor_type": random.choice(ANCHOR_OPTIONS),
    }



DEBUG = True

def choose_shape_string():
    if DEBUG: print(f"Shape: {random.choices(list(SHAPE_WEIGHTS.keys()))} Weights: {random.choices(list(SHAPE_WEIGHTS.values()))}")
    
    return random.choices(
        population=list(SHAPE_WEIGHTS.keys()),
        weights=list(SHAPE_WEIGHTS.values()),
        k=1
    )[0]

def mutate_anchor(params):
    alternatives = [a for a in ANCHOR_OPTIONS if a != params["anchor_type"]]
    if alternatives:
        params["anchor_type"] = random.choice(alternatives)
    return params

def resolve_orientation(orientation_choice):
    if callable(orientation_choice):
        return orientation_choice()
    return orientation_choice

def mutate_orientation(params):
    alternatives = [
        o for o in ORIENTATIONS
        if resolve_orientation(o) != params["orientation"]
    ]

    if alternatives:
        params["orientation"] = resolve_orientation(random.choice(alternatives))

    return params


def mutate_scale(params):
    alternatives = [s for s in SCALING_CONSTANTS if s != params["scale"]]
    if alternatives:
        params["scale"] = random.choice(alternatives)
    return params

def mutate_shape(params):
    current_shape = params["shape_string"]

    alternatives = [
        shape_string
        for shape_string, weight in SHAPE_WEIGHTS.items()
        if weight > 0 and shape_string != current_shape
    ]

    if alternatives:
        params["shape_string"] = random.choice(alternatives)

    return params
def mutate_shape_old(params):
    alternatives = [s for s in SHAPE_STRINGS if s != params["shape_string"]]
    if alternatives:
        params["shape_string"] = random.choice(alternatives)
    return params

def try_make_compound_accent_shape(accent_anchor, next_shape_id, edges_graphed, curve_collision_objects):
    """
    Starts with one valid accent shape.

    Then repeatedly:
      1. makes a new random accent
      2. combines last_working_accent + new_accent into a compound accent
      3. collision-checks the compound
      4. if successful, the compound becomes last_working_accent
      5. if failed, return the previous last_working_accent
    """

    anchor_point = accent_anchor["point"]
    inherited_orientation = accent_anchor["orientation"]

    orientation_candidates = [ACCENT_DEFAULT_ORIENTATION]

    if ACCENT_USE_INHERITED_ORIENTATION_ON_RETRY:
        if inherited_orientation not in orientation_candidates:
            orientation_candidates.append(inherited_orientation)

    # First, find one valid starting accent.
    last_working_accent = try_make_accent_shape(
        accent_anchor=accent_anchor,
        next_shape_id=next_shape_id,
        edges_graphed=edges_graphed,
        curve_collision_objects=curve_collision_objects,
    )

    if last_working_accent is None:
        return None

    # Now keep trying to grow it into larger compound accents.
    for _ in range(MAX_COMPOUND_ACCENT_PARTS - 1):
        chosen_orientation = random.choice(orientation_candidates)
        shape_string = random.choice(ACCENT_SHAPE_STRINGS)

        if RANDOM_ACCENT_SIZE:
            ACCENT_SHAPE_SIZE_RANDOM_SCALER = random.randint(1,4)

        new_accent = makeAccentShape(
            shape_string=shape_string,
            shape_id=next_shape_id,
            center_xy=anchor_point,
            side_length=ACCENT_SHAPE_SIZE_RANDOM_SCALER*ACCENT_SHAPE_SIZE,
            orientation=chosen_orientation,
        )

        candidate_compound = makeCompoundAccent(
            shape_id=next_shape_id,
            center_xy=anchor_point,
            prevAccent=last_working_accent,
            newAccent=new_accent,
            accent_unit_length=ACCENT_UNIT_LENGTH,
            orientation=chosen_orientation,
        )

        if collision_check(anchor_point, candidate_compound, edges_graphed, curve_collision_objects):
            return last_working_accent

        last_working_accent = candidate_compound

    return last_working_accent

def try_make_accent_shape(accent_anchor, next_shape_id, edges_graphed, curve_collision_objects):
    anchor_point = accent_anchor["point"]
    inherited_orientation = accent_anchor["orientation"]

    orientation_candidates = [ACCENT_DEFAULT_ORIENTATION]

    if ACCENT_USE_INHERITED_ORIENTATION_ON_RETRY:
        if inherited_orientation not in orientation_candidates:
            orientation_candidates.append(inherited_orientation)

    for chosen_orientation in orientation_candidates:
        tried_shapes = set()

        for _ in range(ACCENT_RETRY_LIMIT):
            available_shapes = [s for s in ACCENT_SHAPE_STRINGS if s not in tried_shapes]
            if not available_shapes:
                break

            shape_string = random.choice(available_shapes)
            tried_shapes.add(shape_string)

            proposed_shape = makeAccentShape(
                shape_string=shape_string,
                shape_id=next_shape_id,
                center_xy=anchor_point,
                side_length=ACCENT_SHAPE_SIZE,
                orientation=chosen_orientation,
            )

            if not collision_check(anchor_point, proposed_shape, edges_graphed, curve_collision_objects):
                return proposed_shape

    return None

def try_make_noncolliding_shape(popped_node, next_shape_id, retry_counter, edges_graphed, curve_collision_objects):
    """
    Follows the retry spirit requested:
      1) initial random candidate
      2) if collision, retry with new random anchor
      3) then new random orientation
      4) then new random scaling constant
      5) then new random shape
      6) keep repeating until success or retry limit hit
    """
    params = choose_random_parameters()
    seen_candidates = set()

    retry_order = ["anchor", "orientation", "scale", "shape"]
    retry_index = 0

    for _ in range(NUMBER_OF_RETRIES):
        candidate_key = (
            params["shape_string"],
            params["anchor_type"],
            params["orientation"],
            params["scale"],
        )

        if candidate_key in seen_candidates:
            # Even though you asked for repeated retrying in the same order,
            # skipping exact duplicates avoids wasting attempts.
            retry_counter[0] += 1
            step = retry_order[retry_index]
            retry_index = (retry_index + 1) % len(retry_order)

            if step == "anchor":
                params = mutate_anchor(params)
            elif step == "orientation":
                params = mutate_orientation(params)
            elif step == "scale":
                params = mutate_scale(params)
            elif step == "shape":
                params = mutate_shape(params)

            continue

        seen_candidates.add(candidate_key)

        proposed_shape = makeShape(
            shape_string=params["shape_string"],
            shape_id=next_shape_id,
            popped_node=popped_node,
            length=UNIT_LENGTH * params["scale"],
            orientation=params["orientation"],
            anchor_type=params["anchor_type"],
        )

        if not collision_check(popped_node, proposed_shape, edges_graphed, curve_collision_objects):
            return proposed_shape

        retry_counter[0] += 1

        step = retry_order[retry_index]
        retry_index = (retry_index + 1) % len(retry_order)

        if step == "anchor":
            params = mutate_anchor(params)
        elif step == "orientation":
            params = mutate_orientation(params)
        elif step == "scale":
            params = mutate_scale(params)
        elif step == "shape":
            params = mutate_shape(params)

    return None


# ============================================================
# Plotting
# ============================================================
import matplotlib.animation as animation
def plot_shapes_on_ax(ax, shapes):
    ax.clear()

    for shape in shapes:
        for edge in shape.edges:
            (x1, y1), (x2, y2) = edge
            ax.plot([x1, x2], [y1, y2], color="black", linewidth=1)

    ax.set_aspect("equal")
    ax.set_title("Generated Shape Graph")
    ax.grid(False)

def animate_shape_history(shape_history, graphs_per_second=GRAPHS_PER_SECOND, figsize=(8, 8)):
    if not shape_history:
        print("No history to animate.")
        return

    fig, ax = plt.subplots(figsize=figsize)

    interval_ms = 1000 / graphs_per_second

    def update(frame_idx):
        shapes = shape_history[frame_idx]
        plot_shapes_on_ax(ax, shapes)
        ax.set_title(f"Generated Shape Graph | Frame {frame_idx + 1}/{len(shape_history)}")

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(shape_history),
        interval=interval_ms,
        repeat=False
    )

    plt.show()


def plot_shapes(shapes):
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for shape in shapes:
        for edge in shape.edges:
            (x1, y1), (x2, y2) = edge
            ax.plot([x1, x2], [y1, y2], color="black", linewidth=1)

    ax.set_aspect("equal")
    ax.set_title("Generated Shape Graph")
    ax.grid(False)
    plt.show()




def save_snapshots_as_video(snapshots, output_path=VIDEO_OUTPUT_PATH, shapes_per_second=SHAPES_PER_SECOND):
    """
    Converts graph snapshots into a video.

    snapshots should be a list where each entry represents the graph state
    after one shape was added.

    Expected snapshot format:
        snapshots = [
            [((x1, y1), (x2, y2)), ((x3, y3), (x4, y4)), ...],
            [((x1, y1), (x2, y2)), ...],
            ...
        ]

    Each snapshot is a list of edges.
    Each edge is represented as:
        ((x_start, y_start), (x_end, y_end))
    """
    
    if VIDEO_FOLLOW_ALONG:
        def get_snapshot_bounds(snapshot, margin=1.0):
            xs = []
            ys = []

            for edge in snapshot:
                p1, p2 = edge
                xs.extend([p1[0], p2[0]])
                ys.extend([p1[1], p2[1]])

            return (
                min(xs) - margin,
                max(xs) + margin,
                min(ys) - margin,
                max(ys) + margin
            )




    if not snapshots:
        print("No snapshots found. Video was not created.")
        return

    fig, ax = plt.subplots(figsize=VIDEO_FIGSIZE)

    all_x = []
    all_y = []

    #print(f"snapshots: {len(snapshots)}")
    for snapshot in snapshots:
        #print(f"Snapshot:{len(snapshot)} / {len(snapshots)} ")
        for edge in snapshot:
            p1, p2 = edge
            all_x.extend([p1[0], p2[0]])
            all_y.extend([p1[1], p2[1]])


    margin = VIDEO_MARGIN

    if VIDEO_FOLLOW_ALONG:
        xmin, xmax, ymin, ymax = get_snapshot_bounds(snapshots[0], margin)
    else:
        xmin, xmax, ymin, ymax = (
            min(all_x) - margin,
            max(all_x) + margin,
            min(all_y) - margin,
            max(all_y) + margin
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    def draw_frame(frame_index):
        ax.clear()
        current_snapshot = snapshots[frame_index]

        if VIDEO_FOLLOW_ALONG:
            xmin, xmax, ymin, ymax = get_snapshot_bounds(current_snapshot, margin)
        else:
            xmin, xmax, ymin, ymax = (
                min(all_x) - margin,
                max(all_x) + margin,
                min(all_y) - margin,
                max(all_y) + margin
            )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        #current_snapshot = snapshots[frame_index]

        for edge in current_snapshot:
            p1, p2 = edge
            ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                color="black",
                linewidth=VIDEO_LINE_WIDTH
            )

        ax.set_title(f"Shape {frame_index + 1} / {len(snapshots)}")

    animation = FuncAnimation(
        fig,
        draw_frame,
        frames=len(snapshots),
        interval=1000 / shapes_per_second
    )

    writer = FFMpegWriter(fps=shapes_per_second)
    animation.save(output_path, writer=writer, dpi=VIDEO_DPI)

    plt.close(fig)

    print(f"Video saved to: {os.path.abspath(output_path)}")


# ============================================================
# Main Generation
# ============================================================

random.seed(RANDOM_SEED)

shape_counter = 0

retry_counter = [0]

all_shapes = []
edges_graphed = set()

graph_snapshots = []
node_queue = deque()
accent_node_queue = deque()

# Seed with one initial node
initial_node = (0.0, 0.0)
node_queue.append(rounded_point(initial_node))

START_OF_MAIN_SHAPES_GENERATION = 1



OLD_UNIT_LENGTH = UNIT_LENGTH

print(f"Unit Length Inital: {UNIT_LENGTH}")

while num_shapes_plotted < SHAPE_LIMIT and len(node_queue) > 0:
    popped_node = pop_node(node_queue, QUEUE_MODE)
   
    if SCALE_UNIT_SIZE_BY_NUM_SHAPES:
        UNIT_LENGTH = OLD_UNIT_LENGTH * SCALE_UNIT_SIZE_BY_NUM_SHAPES_FACTOR ** num_shapes_plotted
        print(f"num shapes plotted {num_shapes_plotted}")

        print(f"Unit Length {UNIT_LENGTH}")

    if popped_node is None:
        break

    # Duplicate probability: if popped, there is a chance it goes back in the queue
    if random.random() < DUPLICATE_PROBABILITY:
        node_queue.append(popped_node)

    # Node-level growth probability
    if random.random() > INITIAL_GROWTH_PROBABILITY:
        continue

    proposed_shape = try_make_noncolliding_shape(
    popped_node=popped_node,
    next_shape_id=shape_counter,
    retry_counter=retry_counter,
    edges_graphed=edges_graphed,
    curve_collision_objects=curve_collision_objects,
    )

    if proposed_shape is None:
        continue

    # Plot / accept shape
    all_shapes.append(proposed_shape)
    if SAVE_HISTORY:
        shape_history.append(list(all_shapes))

    for edge in proposed_shape.edges:
        edges_graphed.add(edge)
    
    graph_snapshots.append(edges_graphed.copy())

    if proposed_shape.curve_collision_points:
        curve_collision_objects.append({
            "points": proposed_shape.curve_collision_points,
            "radius": proposed_shape.curve_collision_radius,
        })

    # Add all nodes of the new shape to the queue, exactly as you requested
    for node in proposed_shape.nodes:
        node_queue.append(node)

    for accent_anchor in proposed_shape.accent_anchor_nodes:
        accent_node_queue.append(accent_anchor)

    shape_counter += 1
    num_shapes_plotted += 1


START_OF_ACCENT_SHAPES_GENERATION = 1

while len(accent_node_queue) > 0:
    accent_anchor = pop_node(accent_node_queue, QUEUE_MODE)
    if accent_anchor is None:
        break

    proposed_shape = try_make_compound_accent_shape(
        accent_anchor=accent_anchor,
        next_shape_id=shape_counter,
        edges_graphed=edges_graphed,
        curve_collision_objects=curve_collision_objects,
    )

    if proposed_shape is None:
        continue

    all_shapes.append(proposed_shape)
    if SAVE_HISTORY:
        shape_history.append(list(all_shapes))

    for edge in proposed_shape.edges:
        edges_graphed.add(edge)


    if proposed_shape.curve_collision_points:
        curve_collision_objects.append({
            "points": proposed_shape.curve_collision_points,
            "radius": proposed_shape.curve_collision_radius,
        })

    shape_counter += 1

# ============================================================
# Summary
# ============================================================



print("Generation complete.")
print(f"Shapes plotted: {num_shapes_plotted}")
print(f"Retries used:   {retry_counter[0]}")
print(f"Queue leftover: {len(node_queue)}")
print(f"Edges graphed:  {len(edges_graphed)}")

if DEBUG:
    print("\nExample edges_graphed contents:")
    for i, edge in enumerate(edges_graphed):
        print(edge)
        if i >= 9:
            break

if SAVE_VIDEO:
    print(f"Beginning to make video...")
    save_snapshots_as_video(graph_snapshots)
    print(f"Video saved...")

if PLOT_RESULT:
    
    animate_shape_history(shape_history, graphs_per_second=GRAPHS_PER_SECOND, figsize=FIGSIZE)
    

