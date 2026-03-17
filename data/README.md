# Data Directory

Raw log files are not included in this repository due to file size.
Download and extract the following datasets into this directory before running the notebooks.

## Hadoop

Download:
wget "https://zenodo.org/records/8196385/files/Hadoop.zip?download=1" -O Hadoop.zip
unzip Hadoop.zip -d Hadoop/

Expected structure after extraction:
data/Hadoop/
├── application_1445062781478_0001/   (one folder per job)
├── application_1445062781478_0002/
├── ...
└── anomaly_label.csv

## OpenStack

Download:
wget "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1" -O OpenStack.tar.gz
tar -xzf OpenStack.tar.gz -C OpenStack/

Expected structure after extraction:
data/OpenStack/
├── openstack_normal1.log
├── openstack_normal2.log
└── openstack_abnormal.log

## Label Corrections (Hadoop)

Before running the pipeline, note that 6 jobs in the Hadoop dataset have known incorrect
labels documented in GitHub issue #56 of the loghub repository:
https://github.com/logpai/loghub/issues/56

The hadoop_pipeline.ipynb applies these corrections automatically via the
LABEL_CORRECTIONS dict in the CONFIG section. No manual action is needed.
