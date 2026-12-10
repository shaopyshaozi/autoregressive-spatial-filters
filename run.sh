source venv_wsl/bin/activate

python -m sfm.scripts.generate_moving_librimix \
  --split test \
  --start 0 \
  --count 100 \
  --resume \
  --librispeech "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/test-clean/LibriSpeech"

python -m sfm.scripts.generate_moving_librimix \
  --split test \
  --all \
  --resume \
  --librispeech "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/test-clean/LibriSpeech"

python -m sfm.scripts.generate_moving_librimix \
  --split val \
  --all \
  --resume

python -m sfm.scripts.generate_moving_librimix \
  --split train \
  --all \
  --resume \
  --librispeech "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/train-clean-100/LibriSpeech"


# -----------------------------------------------------------------------------------------------------------------------

python -m sfm.scripts.generate_movingMS_librimix --split val --all --resume

python -m sfm.scripts.generate_movingMS_librimix --split test --all --resume --start 2040 --librispeech "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/test-clean/LibriSpeech"

python -m sfm.scripts.generate_movingMS_librimix --split train --all --resume --librispeech "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/train-clean-100/LibriSpeech"


./venv_wsl/bin/python -m sfm.scripts.resume_movingMS_librimix --split test --start 0

./venv_wsl/bin/python -m sfm.scripts.resume_movingMS_librimix --split test --start 0 --batch-size 500

./venv_wsl/bin/python -m sfm.scripts.resume_movingMS_librimix --split train --start 0 --batch-size 200