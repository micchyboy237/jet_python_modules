Example runs:

```bash
python gmm_example.py ugss -n 8 --weight-prior dirichlet_process --pca-components 5 --no-analyze
python gmm_example.py ugss -n auto --weight-prior none
python s3_example.py juc --decomposition pca --compass-x 2 --compass-y 3
python topeax_example.py ugss -p 15 --plot-kind components --hover-chars 120
python clustering_recluster_example.py ugss --dim-reduction pca --min-cluster-size 3 --n-reduce-to 8
python hierarchy_example.py juc --keynmf-n-components 3 --n-subtopics 4 --reduction-method single
```
