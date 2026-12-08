# mlx

Portfolio of projects written during the MLX Institute course

## Build environment

This was built running on a Mac (Silicon) as the dev machine and a RunPod Ubuntu instance with GPU.

Because RunPods are rented for only a few hours at a time, every time you start a new instance, run `./setup_dev.sh`. This assumes you have only one RunPod instance, it queries for that and creates an entry in your `~/.ssh/config` pointing to it. You are also assumed to have a Network Volume on it mounted at `/workspace/`.

We do not set up a Git repo directly on the pod; merely use `rsync` to copy code and data between dev machine and pod.

We use RunPod's ramdisk (in `/dev/shm/`) as the cache for HuggingFace and other downloads to save time. Back this up to permanent storage before terminating your pod to the day:

```
rsync -vrt /dev/shm /workspace/ramdiskbackup/
```

## Week 0 - CNN over MNist data

Week 0's project (written before the course started) was to use CNN to do single-digit recognition on the MNIST data set.

You can train the model with:

```
uv sync --group training
uv run python -m training.train_mnist_cnn --model_path data/mnist_cnn.pth
```

## Week 1 - Hacker News Predictor

### On the dev machine

`uv run python -m training.hn_predict.prepare_indices` prepares preliminary word indices used to train title embeddings.

`uv run python -m training.hn_predict.process_items` takes the OpenPipe/HackerNews dataset and backfills a lot of user data - at post time! into it and creates a new file, `data/posts.parquet`. This needs large RAM and disk space but no GPU.

`uv run python -m training.hn_predict.build_cache` needs to run to prepare a cache used both at the next step and at inference.

`uv run python -m training.hn_predict.mp_preprocess_data` takes the input data and cache and preprocesses it into large tensor files in both training and test sets.

These scripts produce two final input files: `train.pt` and `val.pt`. Upload these to your GPU machine.

### On the GPU

Run `uv run python -m training.hn_predict.train_hurdle_model` to actually train the model. The best output will be in `data/best_quantile_epoch_n.pth` choose the highest value of `n` from the most recent run. Download this to your deployment machine for inference.

### Inference

A simple server environment like AWS Lightsail will do the job.

One-time server setup (run manually once on the server):

```
git clone <repo> ~/mlx
curl -LsSf astral.sh/uv/install.sh | sh
mkdir -p ~/.config/systemd/user && cp ~/mlx/ui/mlx-ui.service ~/.config/systemd/user/
systemctl --user enable --now mlx-ui && loginctl enable-linger $USER
```

1. Install Docker Engine on your server (redis-stack only; all Python runs natively under uv). Docker should be runnable by someone other than root. Follow the instructions on the Docker website.
2. Debug locally.

```
export ENV=./.env.dev
./ui_dev.sh
```

3. Stage the prod path locally (native, no image build):

```
docker compose up -d redis
PORT=8000 ./ui/prod_runner.sh
```

4. Deploy to your server:

```
./deploy.sh
```

## Week 2 - MS Marco Search

1. On your dev machine, run `uv run python -m training.msmarco_search.word2vec_prereq`.
2. Upload the directory `data/msmarco_search` to your GPU.
3. On the GPU run `uv run python -m training.msmarco_search.word2vec`
4. Download `data/word2vec_skipgram.pth` back to dev
5. On dev, run `uv run python -m training.msmarco_search.preprocess_data`
6. Upload `data/ms_marco_data.pt` back to GPU.
7. On GPU run `uv run python -m training.msmarco_search.train_models`
8. Download `data/twin_towers.pth` from GPU.
9. On the UX machine run `./ui_dev.sh`
10. While Redis and the webserver are running, run `uv run python -m training.store_documents`. This builds the index.
11. Stage the prod path natively with `docker compose up -d redis` + `PORT=8000 ./ui/prod_runner.sh`
12. If it works, ship it with `./deploy.sh`

## Week 3 - 4-way image recogniser

```
# dev machine
uv run python -m training.complex_mnist.create_composite_images
rsync data/composite*.pt <GPU>:/<path>/data/
# GPU
uv run python -m training.complex_mnist.train_complex_model
# dev machine
rsync <GPU>L:/path/data/complex_mnist.pth data/
./ui_dev.sh
```

## Week 4 - Image captioner

On some hardwares, CUDA registers as unavailable. You can run `check_gpu.py` to sometimes correct this.

```
# Generate synthetic dataset from COCO
uv run python -m training.image_caption.download_coco
uv run python -m training.image_caption.synthetic_generator
uv run python -m training.image_caption.fix_metadata
uv run python -m training.image_caption.precompute_images --max_vision_tokens 257 --official_captions
uv run python -m training.image_caption.train_models --epochs 20 --official_captions --max_vision_tokens 257 --accumulation_steps 4 --max_batch_size 512
uv run python -m training.image_caption.train_models --epochs 6 --max_vision_tokens 257 --accumulation_steps 4 --max_batch_size 512 --finetune_from data/official_coco_model.pth
```

Before inference, run `uv run python -m training.image_caption.coco_urls` to download the validation set image URLs to infer with. You can also use `--split=test` if you want to use Coco's test set, but that does not come with reference captions.

## Week 5a - Urban sounds

```
# GPU
uv run python -m training.urban_sounds.audio_data
uv run python -m training.urban_sounds.train_model
```

This was demonstration exercise which merely attempted to train the model, not use it.

## Week 5b - Audio transcode

This does not have training of its own. Instead, we have live single-step gradient descent. The backend therefore requires a GPU. Run it with  `uv run python api/server.py`. 

This has a separate UX written in TypeScript. Run it with `cd audio_transcode && npm run dev`.

## Week 6 - Reddit summariser

```
# GPU
uv run python -m training.reddit_summariser.sft
uv run python -m training.reddit_summariser.reward
uv run python -m training.reddit_summariser.ppo
```