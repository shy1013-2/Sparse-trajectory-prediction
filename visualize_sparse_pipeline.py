import sys

import lbebm3D


if __name__ == '__main__':
    if '--visualize_sparse_pipeline' not in sys.argv[1:]:
        sys.argv.insert(1, '--visualize_sparse_pipeline')
    lbebm3D.main()
