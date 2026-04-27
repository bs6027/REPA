import random
import math

def simulate_stub(seed):
    rng = random.Random(seed)
    
    def get_score():
        hook = rng.uniform(0.2, 0.9)
        collab = rng.uniform(0.0, 0.5)
        # simplistic base
        return 0.5 * 10 * hook + collab * 0.8 # followers_log ~ 10

    a = get_score()
    b = get_score()
    print(f"A: {a:.3f}, B: {b:.3f}")

simulate_stub(99)
simulate_stub(99)
simulate_stub(99)
