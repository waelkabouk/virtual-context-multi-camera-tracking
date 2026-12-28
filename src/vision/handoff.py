"""Cross-camera identity hand-off between the views of the composite frame."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from ..utils.exceptions import ConfigError
from .tracker import view_index

PENDING = 0            # shown while a vehicle entering at a seam is being identified
DECISION_FRAMES = 12   # frames observed after entry before an identity is chosen
PATIENCE_FRAMES = 90   # the same for vehicles that stand still or are cut off at the seam
MIN_TRACK_FRAMES = 5   # shorter tracks are noise and cannot hand over an identity
MOTION_WINDOW = 15     # frames used to measure the direction of travel
MIN_MOTION = 1.0       # pixels travelled over the window to count as moving
APPEARANCE_WEIGHT = 2.0  # weight of appearance difference (0..2) against timing error
TRAIT_WEIGHT = 0.3     # weight of the difference in size and body colour
MAX_TINT_GAP = 14.0    # largest difference in body tint (Lab a, b) that light can explain
MAX_TIMING_ERROR = 1.6  # in units of the route's tolerance
FORGET_FRAMES = 1500
MAX_LOOKS = 3          # clearest images of a vehicle kept for comparison
WAIT_ERROR = 1.0       # timing error of the least likely waiting time that a route allows
TAKE_BACK = 0.3        # a match this much cheaper takes an ID away from the vehicle that got it
PARKED_FRAMES = 30     # a track that stood still this long since it appeared is a parked vehicle
MAX_HIDDEN_FRAMES = 120  # longest time a vehicle is assumed to drive unseen inside a view
PARKED_DRIFT = 6.0     # pixels its box may wander meanwhile

MOTORCYCLE = 3  # COCO class index of the detector


@dataclass
class HandoffRoute:
    """One way a vehicle can travel from one camera view to the next.

    Zones are (x1, y1, x2, y2) fractions of the view and are tested against the
    bottom centre of the vehicle box. The lag is the usual number of frames from
    leaving the source view to the first detection in the target view. "Leaving"
    is the last detection, or with `front_clock` the moment the front of the
    vehicle got as far as it would (for views where vehicles slide out slowly).
    Matches costing more than `max_cost` are refused and the vehicle gets a new
    ID; routes with a steady travel time can afford a higher limit. Vehicles
    that look more different than `max_difference` never match, however good the
    timing. `wait` is the number of frames a vehicle may need on top of the lag.
    With `queue` they line up between the views, e.g. at a traffic light, and
    arrive in the order in which they left. `decide_frames` is how long an
    entering vehicle is observed before it gets its ID.
    """
    name: str
    source: int
    target: int
    direction: int
    exit_zone: Tuple[float, float, float, float]
    entry_zone: Tuple[float, float, float, float]
    lag: float
    tolerance: float
    front_clock: bool = False
    max_cost: float = 2.0
    max_difference: float = 2.05
    wait: float = 0.0
    queue: bool = False
    decide_frames: int = DECISION_FRAMES

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HandoffRoute':
        """Build a route from a preset entry."""
        try:
            return cls(
                name=str(data['name']),
                source=int(data['source']),
                target=int(data['target']),
                direction={'right': 1, 'left': -1}[data['direction']],
                exit_zone=tuple(float(v) for v in data['exit_zone']),
                entry_zone=tuple(float(v) for v in data['entry_zone']),
                lag=float(data['lag_frames']),
                tolerance=float(data['tolerance_frames']),
                front_clock=bool(data.get('front_clock', False)),
                max_cost=float(data.get('max_cost', cls.max_cost)),
                max_difference=float(data.get('max_difference', cls.max_difference)),
                wait=float(data.get('wait_frames', cls.wait)),
                queue=bool(data.get('queue', cls.queue)),
                decide_frames=int(data.get('decide_frames', cls.decide_frames))
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ConfigError(f"Invalid hand-off route {data}: {e}") from e


@dataclass
class _Look:
    """One image of a vehicle."""
    score: float
    crop: np.ndarray
    clipped: bool = False  # cut off by the border of the view
    vector: Optional[Future] = None  # appearance vector, computed in the background


@dataclass
class _Track:
    """What is remembered about one tracker ID."""
    view: int
    born: int
    history: List[Tuple[int, float, float]] = field(default_factory=list)
    frames: int = 0
    motorcycle: float = 0.0  # detector votes for (+) and against (-) a motorcycle
    looks: List[_Look] = field(default_factory=list)
    signature: Optional[np.ndarray] = None
    traits: Optional[np.ndarray] = None
    right_edge: Tuple[float, int] = (-np.inf, 0)  # furthest front position and its frame
    left_edge: Tuple[float, int] = (np.inf, 0)
    global_id: int = PENDING
    fallback_id: int = PENDING  # ID to keep if a restarted track matches nothing
    entry: Optional[Tuple[int, float, float]] = None  # where it was found, like in `history`
    entry_speed: float = 0.0  # pixels per frame just after that
    parked_at: Optional[float] = None  # position while it has not moved since it appeared
    routes: List[HandoffRoute] = field(default_factory=list)
    used: bool = False
    taker: Optional['_Track'] = None  # vehicle that got this ID, and what the match cost
    taker_cost: float = 0.0


class SeamHandoff:
    """Gives a vehicle entering a view the ID it had in the neighbouring view."""

    def __init__(
        self,
        routes: Sequence[HandoffRoute],
        seams: Sequence[int],
        frame_size: Tuple[int, int],
        embedder: Callable[[List[np.ndarray]], np.ndarray]
    ):
        """
        Initialize hand-off state for one run.

        Args:
            routes: Known routes between the views
            seams: X positions of the boundaries between views
            frame_size: Composite (width, height)
            embedder: Turns a list of BGR vehicle crops into an array of unit
                feature vectors
        """
        self.routes = list(routes)
        self.seams = list(seams)
        longest = max((r.lag + r.wait + MAX_TIMING_ERROR * r.tolerance for r in self.routes), default=0)
        self._forget_after = max(FORGET_FRAMES, longest + MAX_HIDDEN_FRAMES)
        self.width, self.height = frame_size
        self.edges = [0, *self.seams, self.width]
        self.links: List[Tuple[str, int, int, int, int]] = []
        self._tracks: Dict[int, _Track] = {}
        self._leaving: Dict[int, _Track] = {}  # vehicles at an exit, to be compared soon
        self._next_id = 1
        self._frame = -1
        self._embedder = embedder
        self._background = ThreadPoolExecutor(max_workers=1, thread_name_prefix='reid')
        self._last_job: Optional[Future] = None
        self._stats: Dict[int, Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def update(self, tracks: np.ndarray, sources: Sequence[np.ndarray]) -> List[int]:
        """
        Turn tracker IDs into IDs that are consistent over all views.

        Args:
            tracks: Array (N, 7) from VehicleTracker.update()
            sources: BGR image of each view in its original resolution, showing
                the same region as the view in the composite

        Returns:
            Global ID per track (PENDING while still being identified)
        """
        self._frame += 1
        views = view_index(tracks, self.seams) if len(tracks) else []
        deciding = []
        ids = [int(i) for i in tracks[:, 4]] if len(tracks) else []

        for row, track_id, view in zip(tracks, ids, views):
            view = int(view)
            point = self._anchor(row, view)
            track = self._tracks.get(track_id)
            if track is None:
                track = _Track(view=view, born=self._frame)
                track.routes = [r for r in self.routes
                                if r.target == view and _inside(point, r.entry_zone)] if self._frame else []
                self._tracks[track_id] = track
                track.parked_at = (row[0] + row[2]) / 2
                if not track.routes:
                    self._new_identity(track)
            self._check_parked(track, row, point)
            track.frames += 1
            track.motorcycle += float(row[5]) if int(row[6]) == MOTORCYCLE else -float(row[5])
            track.history.append((self._frame, (row[0] + row[2]) / 2, point[1]))
            del track.history[:-MOTION_WINDOW - 1]
            if track.entry is None:
                track.entry = track.history[-1]
            elif self._frame - track.born <= DECISION_FRAMES:
                track.entry_speed = _speed(track.entry, track.history[-1])
            if row[2] > track.right_edge[0] + 2:
                track.right_edge = (float(row[2]), self._frame)
            if row[0] < track.left_edge[0] - 2:
                track.left_edge = (float(row[0]), self._frame)
            self._look(sources, row, track, tracks)
            if track.global_id == PENDING and self._ready(track):
                deciding.append(track)

        if deciding:
            self._decide(deciding)
        self._prepare(ids)
        if self._frame % 300 == 0:
            self._forget()
        return [self._tracks[i].global_id for i in ids]

    def _anchor(self, row: np.ndarray, view: int) -> Tuple[float, float]:
        """Bottom centre of a box as fractions of its view."""
        left, right = self.edges[view], self.edges[view + 1]
        return ((row[0] + row[2]) / 2 - left) / (right - left), row[3] / self.height

    def _check_parked(self, track: _Track, row: np.ndarray, point: Tuple[float, float]) -> None:
        """
        Identify a vehicle again when its "parked" track drives off at a seam.

        A vehicle that enters right in front of a parked one often takes over its
        track. It is treated like any other vehicle that appears at the seam.
        """
        if track.parked_at is None or abs((row[0] + row[2]) / 2 - track.parked_at) <= PARKED_DRIFT:
            return
        track.parked_at = None
        routes = [r for r in self.routes if r.target == track.view and _inside(point, r.entry_zone)]
        if self._frame - track.born < PARKED_FRAMES or not routes or track.global_id == PENDING:
            return
        track.fallback_id, track.global_id = track.global_id, PENDING
        track.routes, track.born = routes, self._frame
        track.looks, track.signature, track.entry = [], None, None
        track.motorcycle = 0.0

    def _new_identity(self, track: _Track) -> None:
        if track.fallback_id != PENDING:
            track.global_id = track.fallback_id
            return
        track.global_id = self._next_id
        self._next_id += 1

    def _look(self, sources: Sequence[np.ndarray], row: np.ndarray, track: _Track, tracks: np.ndarray) -> None:
        """Keep the clearest images of a vehicle that may use a route."""
        if track.frames % 4 != 1 or not any(track.view in (r.source, r.target) for r in self.routes):
            return
        left, right = self.edges[track.view], self.edges[track.view + 1]
        x1, x2 = max(float(row[0]), left), min(float(row[2]), right)
        y1, y2 = max(float(row[1]), 0), min(float(row[3]), self.height)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return
        clipped = x1 <= left + 3 or x2 >= right - 3 or y2 >= self.height - 3
        score = (x2 - x1) * (y2 - y1) * (0.3 if clipped else 1.0)
        score *= 1 - 0.8 * _covered((x1, y1, x2, y2), row, tracks)
        if len(track.looks) == MAX_LOOKS and score <= track.looks[-1].score:
            return
        image = sources[track.view]
        sx, sy = image.shape[1] / (right - left), image.shape[0] / self.height
        crop = image[int(y1 * sy):int(y2 * sy), int((x1 - left) * sx):int((x2 - left) * sx)]
        track.looks.append(_Look(score, crop.copy(), clipped))
        track.looks.sort(key=lambda look: -look.score)
        del track.looks[MAX_LOOKS:]
        track.signature = None

    def _embed(self, look: _Look) -> None:
        """Start computing the appearance vector of an image, unless it was started before."""
        if look.vector is None:
            look.vector = self._last_job = self._background.submit(lambda: self._embedder([look.crop])[0])

    def _prepare(self, ids: List[int]) -> None:
        """
        Embed images that the next decisions will probably need.

        This changes no result. It only spreads the work, because embedding all
        candidates in the frame of the decision would stall the video.
        """
        visible = [self._tracks[i] for i in ids]
        for track_id, track in zip(ids, visible):
            if not track.used and any(
                track.view == route.source and _moves(track, route.direction)
                and _inside(self._last_anchor(track), route.exit_zone) for route in self.routes
            ):
                self._leaving[track_id] = track
        if self._last_job is not None and not self._last_job.done():
            return

        entering = [track for track in visible if track.global_id == PENDING]
        gone = [track for i, track in self._leaving.items() if i not in ids]
        # Images of vehicles still in view may be replaced by better ones, so they come last
        for track in [*entering, *gone, *self._leaving.values()]:
            for look in track.looks:
                if look.vector is None:
                    self._embed(look)
                    return

        # Everything is up to date: forget the vehicles that cannot get new images
        self._leaving = {i: track for i, track in self._leaving.items() if i in ids}

    def _sign(self, tracks: List[_Track]) -> None:
        """Compute appearance vectors for tracks that do not have one yet."""
        for track in tracks:
            if track.signature is not None or not track.looks:
                continue
            for look in track.looks:
                self._embed(look)
            track.signature = np.mean([look.vector.result() for look in track.looks], axis=0)
            track.traits = np.mean([_traits(look.crop) for look in track.looks], axis=0)
            # Running statistics per view remove what all vehicles there have in common
            count, look, mean, square = self._stats.get(track.view, (0, 0.0, 0.0, 0.0))
            weight = max(1.0 / (count + 1), 0.01)
            self._stats[track.view] = (
                count + 1,
                look + weight * (track.signature - look),
                mean + weight * (track.traits - mean),
                square + weight * (track.traits ** 2 - square)
            )

    def _difference(self, a: _Track, b: _Track) -> float:
        """Weighted appearance difference of two vehicles."""
        if a.signature is None or b.signature is None:
            return APPEARANCE_WEIGHT + TRAIT_WEIGHT
        vectors, traits = [], []
        for track in (a, b):
            count, look, mean, square = self._stats[track.view]
            ready = count >= 8
            vector = track.signature - look if ready else track.signature
            vectors.append(vector / (np.linalg.norm(vector) + 1e-6))
            spread = np.sqrt(np.maximum(square - mean ** 2, 1e-6))
            traits.append(np.clip((track.traits - mean) / spread, -3, 3) if ready else np.zeros(len(mean)))
        similarity = float(vectors[0] @ vectors[1])
        trait_gap = float(np.mean((traits[0] - traits[1]) ** 2)) / 2
        return APPEARANCE_WEIGHT * (1 - similarity) + TRAIT_WEIGHT * trait_gap

    def _ready(self, track: _Track) -> bool:
        """Whether enough of an entering vehicle was seen to choose its identity."""
        age = self._frame - track.born
        if age < min(route.decide_frames for route in track.routes) or age >= PATIENCE_FRAMES:
            return age >= PATIENCE_FRAMES
        return (any(not look.clipped for look in track.looks)
                and any(_entered(track, route.direction) for route in track.routes))

    def _frames_to_edge(self, view: int, point: Tuple[int, float, float], speed: float, side: int) -> float:
        """
        Frames a vehicle needs between a point and the left (-1) or right (1) edge of its view.

        Vehicles behind trees or posts are found late or lost early. Their speed
        tells when they really crossed the edge.
        """
        distance = abs(self.edges[view + (side > 0)] - point[1])
        return min(distance / max(speed, 0.1), MAX_HIDDEN_FRAMES)

    def _timing_error(self, track: _Track, other: _Track, route: HandoffRoute) -> float:
        """Deviation from the usual travel time, in units of the tolerance."""
        if route.front_clock:
            left_at = other.right_edge[1] if route.direction > 0 else other.left_edge[1]
        else:
            first, last = other.history[0], other.history[-1]
            left_at = last[0] + self._frames_to_edge(other.view, last, _speed(first, last), route.direction)
        entered_at = track.born - self._frames_to_edge(
            track.view, track.entry, track.entry_speed, -route.direction)
        late = entered_at - left_at - route.lag
        if late <= 0 or route.wait <= 0:
            return late / route.tolerance
        if late <= route.wait:
            # In a queue the vehicle that has waited longest is next, elsewhere waiting is unusual
            waited = late / route.wait
            return WAIT_ERROR * (1 - waited if route.queue else waited)
        return (0 if route.queue else WAIT_ERROR) + (late - route.wait) / route.tolerance

    def _decide(self, tracks: List[_Track]) -> None:
        """Choose identities for the vehicles that finished entering."""
        candidates = []
        for track in tracks:
            for route in track.routes:
                if not _entered(track, route.direction):
                    continue
                for track_id, other in self._tracks.items():
                    if (other is track or other.view != route.source or other.global_id == PENDING
                            or other.frames < MIN_TRACK_FRAMES or not _moves(other, route.direction)
                            or not _inside(self._last_anchor(other), route.exit_zone)
                            or (track.motorcycle > 0) != (other.motorcycle > 0)):
                        continue
                    error = self._timing_error(track, other, route)
                    if abs(error) <= MAX_TIMING_ERROR:
                        candidates.append((track, other, track_id, route, error))

        self._sign(tracks + [c[1] for c in candidates])
        options = []
        for n, (track, other, _, route, error) in enumerate(candidates):
            difference = self._difference(track, other)
            if difference <= route.max_difference and not _other_colour(track, other):
                options.append((error ** 2 + difference, n))
        options.sort()
        for cost, n in options:
            track, other, track_id, route, _ = candidates[n]
            if cost > route.max_cost or track.global_id != PENDING:
                continue
            if other.used:
                # Only the last vehicle with this ID can lose it, or the ID would be in two places
                if other.taker is None or other.taker.used or cost > other.taker_cost - TAKE_BACK:
                    continue
                other.taker.fallback_id = PENDING
                self._new_identity(other.taker)
            track.global_id = other.global_id
            other.used, other.taker, other.taker_cost = True, track, cost
            self.links.append((route.name, other.global_id, other.history[-1][0], track.born, track_id))
        for track in tracks:
            if track.global_id == PENDING:
                self._new_identity(track)

    def _last_anchor(self, track: _Track) -> Tuple[float, float]:
        left, right = self.edges[track.view], self.edges[track.view + 1]
        _, center, bottom = track.history[-1]
        return (center - left) / (right - left), bottom

    def _forget(self) -> None:
        """Drop tracks that are too old to matter."""
        for track_id in [i for i, t in self._tracks.items()
                         if self._frame - t.history[-1][0] > self._forget_after]:
            del self._tracks[track_id]


def _traits(crop: np.ndarray) -> np.ndarray:
    """Body colour (Lab) and logarithmic size of a vehicle."""
    height, width = crop.shape[:2]
    body = crop[height // 4:height - height // 4, width // 5:width - width // 5]
    lab = cv2.cvtColor(cv2.resize(body, (12, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    colour = lab.reshape(-1, 3).astype(np.float32).mean(axis=0)
    return np.array([*colour, np.log(width), np.log(height)], dtype=np.float32)


def _covered(box: Tuple[float, float, float, float], row: np.ndarray, tracks: np.ndarray) -> float:
    """Largest fraction of a box that another vehicle's box covers."""
    others = tracks[tracks[:, 4] != row[4]]
    if len(others) == 0:
        return 0.0
    width = np.minimum(others[:, 2], box[2]) - np.maximum(others[:, 0], box[0])
    height = np.minimum(others[:, 3], box[3]) - np.maximum(others[:, 1], box[1])
    shared = np.maximum(width, 0) * np.maximum(height, 0)
    return min(1.0, float(shared.max()) / ((box[2] - box[0]) * (box[3] - box[1])))


def _inside(point: Tuple[float, float], zone: Tuple[float, float, float, float]) -> bool:
    return zone[0] <= point[0] <= zone[2] and zone[1] <= point[1] <= zone[3]


def _other_colour(a: _Track, b: _Track) -> bool:
    """Whether two vehicles clearly have a different paint, e.g. yellow and white."""
    if a.traits is None or b.traits is None:
        return False
    first, second = a.traits[1:3] - 128, b.traits[1:3] - 128
    if np.linalg.norm(first - second) <= MAX_TINT_GAP:
        return False
    # Sunlight changes how strong a paint looks, but hardly its hue
    strength = float(np.linalg.norm(first) * np.linalg.norm(second))
    both_painted = min(np.linalg.norm(first), np.linalg.norm(second)) >= 8
    return not (both_painted and float(first @ second) >= 0.85 * strength)


def _speed(first: Tuple[int, float, float], last: Tuple[int, float, float]) -> float:
    """Pixels per frame between two points of a track."""
    return abs(last[1] - first[1]) / max(last[0] - first[0], 1)


def _entered(track: _Track, direction: int) -> bool:
    """Whether a vehicle has moved into its view since it was found."""
    return direction * (track.history[-1][1] - track.entry[1]) >= MIN_MOTION


def _moves(track: _Track, direction: int) -> bool:
    return direction * (track.history[-1][1] - track.history[0][1]) >= MIN_MOTION
