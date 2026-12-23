"""自走車模擬：軌道讀取、運動方程式、三向距離感測器、碰撞與終點判定（全部自行實作，只用 math/numpy）。"""
import math

CAR_RADIUS = 3.0      # 車體直徑 6
CAR_LENGTH = 6.0      # 運動方程式中的 b（車身長度）
WHEEL_MIN, WHEEL_MAX = -40.0, 40.0
PHI_MIN, PHI_MAX = -90.0, 270.0
MAX_STEPS = 1000


class Track:
    def __init__(self, start, goal_p1, goal_p2, points):
        self.start = start                    # (x, y, phi)
        self.goal = (min(goal_p1[0], goal_p2[0]), max(goal_p1[0], goal_p2[0]),
                     min(goal_p1[1], goal_p2[1]), max(goal_p1[1], goal_p2[1]))
        self.points = points                  # 封閉折線
        self.walls = [(points[i], points[i + 1]) for i in range(len(points) - 1)]

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8-sig') as f:
            rows = [[float(v) for v in line.replace(' ', '').split(',')]
                    for line in f if line.strip()]
        return cls(tuple(rows[0][:3]), tuple(rows[1][:2]), tuple(rows[2][:2]),
                   [tuple(r[:2]) for r in rows[3:]])

    def start_line(self):
        """起跑線兩端：從起點往車身左右方向延伸到牆面。"""
        x, y, phi = self.start
        ends = []
        for deg in (phi + 90, phi - 90):
            d = ray_distance(x, y, deg, self.walls)
            ends.append((x + d * math.cos(math.radians(deg)), y + d * math.sin(math.radians(deg))))
        return tuple(zip(*ends))

    def in_goal(self, x, y):
        x0, x1, y0, y1 = self.goal
        return x0 <= x <= x1 and y0 <= y <= y1


def ray_distance(x, y, deg, walls):
    """從 (x, y) 往 deg 方向射出的射線，到最近牆面的距離。"""
    dx, dy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    best = math.inf
    for (x1, y1), (x2, y2) in walls:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        wx, wy = x1 - x, y1 - y
        t = (wx * ey - wy * ex) / den          # 射線參數
        u = (wx * dy - wy * dx) / den          # 牆段參數
        if t >= 0 and -1e-9 <= u <= 1 + 1e-9:
            best = min(best, t)
    return best


def point_segment_distance(px, py, seg):
    (x1, y1), (x2, y2) = seg
    ex, ey = x2 - x1, y2 - y1
    L2 = ex * ex + ey * ey
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x1) * ex + (py - y1) * ey) / L2))
    return math.hypot(px - (x1 + t * ex), py - (y1 + t * ey))


def wrap_phi(phi):
    while phi > PHI_MAX:
        phi -= 360
    while phi < PHI_MIN:
        phi += 360
    return phi


class Car:
    def __init__(self, track):
        self.track = track
        self.reset()

    def reset(self):
        self.x, self.y, self.phi = self.track.start
        self.theta = 0.0

    def sensors(self):
        """回傳 [前, 右, 左] 距離（右 = phi-45°, 左 = phi+45°）。"""
        w = self.track.walls
        return [ray_distance(self.x, self.y, self.phi, w),
                ray_distance(self.x, self.y, self.phi - 45, w),
                ray_distance(self.x, self.y, self.phi + 45, w)]

    def step(self, theta):
        """依方向盤角度 theta（度，右轉為正）推進一個時間步。"""
        self.theta = max(WHEEL_MIN, min(WHEEL_MAX, theta))
        p, t = math.radians(self.phi), math.radians(self.theta)
        self.x += math.cos(p + t) + math.sin(t) * math.sin(p)
        self.y += math.sin(p + t) - math.sin(t) * math.cos(p)
        self.phi = wrap_phi(math.degrees(p - math.asin(2 * math.sin(t) / CAR_LENGTH)))

    def crashed(self):
        return any(point_segment_distance(self.x, self.y, w) < CAR_RADIUS
                   for w in self.track.walls)

    def arrived(self):
        return self.track.in_goal(self.x, self.y)


def simulate(track, predict, use_xy=False, max_steps=MAX_STEPS):
    """以模型控制車子直到抵達終點／撞牆／超過步數。

    predict(features) -> 方向盤角度；use_xy=True 時輸入為 [x, y, 前, 右, 左]。
    回傳 (records, status)，records 每筆為 [x, y, 前, 右, 左, theta, phi]。
    """
    car = Car(track)
    records = []
    for _ in range(max_steps):
        f, r, l = car.sensors()
        feats = [car.x, car.y, f, r, l] if use_xy else [f, r, l]
        theta = max(WHEEL_MIN, min(WHEEL_MAX, float(predict(feats))))
        records.append([car.x, car.y, f, r, l, theta, car.phi])
        car.step(theta)
        if car.arrived():
            records.append(_final_record(car))
            return records, 'goal'
        if car.crashed():
            records.append(_final_record(car))
            return records, 'crash'
    return records, 'timeout'


def _final_record(car):
    f, r, l = car.sensors()
    return [car.x, car.y, f, r, l, 0.0, car.phi]


def save_track_file(records, path, dims):
    """輸出 track4D（dims=4）或 track6D（dims=6）：角度為 degree，空格分隔，小數 7 位。"""
    with open(path, 'w', encoding='utf-8', newline='\n') as fp:
        for x, y, f, r, l, th, _ in records:
            vals = [f, r, l, th] if dims == 4 else [x, y, f, r, l, th]
            fp.write(' '.join(f'{v:.7f}' for v in vals) + '\n')


def load_record_file(path):
    """讀取 4D 或 6D 移動紀錄檔，回傳 (rows, dims)。"""
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            vals = line.split()
            if vals:
                rows.append([float(v) for v in vals])
    dims = len(rows[0]) if rows else 0
    if dims not in (4, 6):
        raise ValueError('紀錄檔每行必須是 4 或 6 個數值')
    return rows, dims


def replay(track, rows, dims, max_steps=MAX_STEPS):
    """依紀錄檔中的方向盤角度重新驅動車子，並做碰撞偵測（撞牆或到終點自動停止）。"""
    car = Car(track)
    records = []
    for row in rows[:max_steps]:
        theta = row[-1]
        f, r, l = car.sensors()
        records.append([car.x, car.y, f, r, l, theta, car.phi])
        car.step(theta)
        if car.arrived():
            records.append(_final_record(car))
            return records, 'goal'
        if car.crashed():
            records.append(_final_record(car))
            return records, 'crash'
    return records, 'end'
