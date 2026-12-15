import numpy as np

from lib.core_utils import plot_numpy_file, append_to_numpy



def test_print_np_file():
    path = "logs/cloth_transport-2025_12_23_031145"+"/training"+"/evaluation_metrics"
    
    rewards = np.random.rand(1000)

    append_to_numpy(path, "TEST_REWARDS", rewards)
    plot_numpy_file(path, f"TEST_REWARDS")






if __name__ == "__main__":
    test_print_np_file()