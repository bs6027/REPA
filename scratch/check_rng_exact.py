import random
import math

def simulate_stub(followers_a, followers_b):
    rng = random.Random(99)
    
    def get_score(followers):
        f_log = math.log1p(followers)
        hook = rng.uniform(0.2, 0.9)
        collab = rng.uniform(0.0, 0.5)
        base = 0.5 * f_log * hook + collab * 0.8
        noise = rng.gauss(0, 0.15)
        likes_log = max(0.0, base + noise + rng.gauss(0, 0.1))
        reposts_log = max(0.0, likes_log * 0.6 + rng.gauss(0, 0.08))
        comments_log = max(0.0, likes_log * 0.4 + rng.gauss(0, 0.06))
        er_log = max(0.0, (likes_log + reposts_log + comments_log) / 3.0)
        return er_log

    a = get_score(followers_a)
    b = get_score(followers_b)
    print(f"A: {a:.3f}, B: {b:.3f}")

simulate_stub(33600, 21600)
