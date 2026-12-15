
from lib.trackers import Clock

def test_clock():
    max_frame = 10
    clock =Clock(max_frame=max_frame)

    for i in range(max_frame):
        clock.tick('t')

    print(f"Frame: {clock.get('frame')}")
    print(f"Max_frame: {clock.get('max_frame')}")

    clock.set('max_episodes', 10)
    print(f"max_episodes: {clock.get('max_episodes')}")

    clock.tick('epi')
    clock.tick('epi')
    print(f"Epi: {clock.get('epi')}")
    clock.tick('instance') 

    clock.reset()
    print(f"Instance: {clock.get('instance')}")  
    print(f"max_episodes: {clock.get('max_episodes')}") 

    clock.load(20)
    print(f"Frame: {clock.get('frame')}")
    print(f"Epi: {clock.get('epi')}")
    print(f"Instance: {clock.get('instance')}")  
    print(f"max_episodes: {clock.get('max_episodes')}") 



if __name__ == "__main__":
    test_clock()