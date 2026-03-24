""" Finetuning a NeoBERT model for sequence classification on GLUE or Super GLUE."""

import shutil
import json
import math
import os
import random
import datetime

import numpy as np

#from NeoBERT.NeoBERT_dev.src.neobert.contrastive import metrics
from ..pretraining.losses import general_mop_loss_fn_balanced
from ..analysis import AnalysisFinetuning

import evaluate
import torch
from torch.nn import CrossEntropyLoss, MSELoss
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed, ProjectConfiguration, DistributedType
from datasets import load_dataset, ClassLabel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from functools import partial

from omegaconf import OmegaConf, DictConfig

from transformers import (
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
    get_scheduler,
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForMaskedLM,
)
# from deepspeed.utils.zero_to_fp32 import load_state_dict_from_zero_checkpoint

from neobert.model import NeoBERTForSequenceClassification, NeoBERTConfig # ,NomicBERTForSequenceClassification
from neobert.tokenizer import get_tokenizer
from .process import process_function
from ..dataloader import get_dataloader
from ..scheduler import get_scheduler

logger = get_logger(__name__)

TASK_TO_METRIC = {
    "stsb": "eval_pearson",
    "cola": "eval_matthews_correlation",
    "qqp": "eval_f1",
    "sst2": "eval_accuracy",
    "mnli": "eval_accuracy",
    "mrpc": "eval_accuracy",
    "qnli": "eval_accuracy",
    "rte": "eval_accuracy",
    "wnli": "eval_accuracy",
    "snli": "eval_accuracy",
    "allnli": "eval_accuracy",
}

TASK_TO_TRANSFER_FROM = {
    "mnli": "snli",
    "qnli": "mnli",
    "wnli": "allnli",
    "stsb": "mnli",
    "mrpc": "mnli",
    "rte": "mnli",
}

def get_evaluation(
    model,
    dataloader,
    is_regression,
    metric=None,
    accelerator=None,
    dtype_pad_mask=torch.float32,
    return_predictions=False,
    compute_metric=True,
    flash_attention=False,
    metrics_dict=None,
    analysistraining=None,
    num_labels=None,
    training_step=None
):
    samples_seen = 0
    predictions = torch.Tensor()
    eval_metric = None
    progress_bar = tqdm(range(len(dataloader)), desc="Running evaluation...")
    for step, batch in tqdm(enumerate(dataloader)):
        #for fast eval for testing
        # if step >10:
        #     break

        progress_bar.update(1)
        with torch.no_grad():
            if flash_attention:
                pad_mask = torch.where(batch["attention_mask"] == 1, float(0.0), float("-inf")).type(dtype_pad_mask)
            else:
                pad_mask = batch["attention_mask"].type(dtype_pad_mask)
            model_output = model(batch["input_ids"], pad_mask, output_expert_usage_loss=True, output_router_logits=True)
            logits = model_output["logits"]

            if analysistraining is not None:
                analysistraining(batch, model_output, step,training_step, metrics_dict, is_regression, num_labels, dataloader,training=False)


        if not is_regression:
            batch_predictions = logits.argmax(dim=-1)
        else:
            batch_predictions = logits.squeeze()

        if compute_metric:
            if accelerator is not None:
                batch_predictions, references = accelerator.gather((batch_predictions, batch["labels"]))
                # If we are in a multiprocess environment, the last batch has duplicates
                if accelerator.num_processes > 1:
                    if step == len(dataloader) - 1:
                        batch_predictions = batch_predictions[: len(dataloader.dataset) - samples_seen]
                        references = references[: len(dataloader.dataset) - samples_seen]
                    else:
                        samples_seen += references.shape[0]
            else:
                references = batch["labels"]

            metric.add_batch(
                predictions=batch_predictions,
                references=references,
            )

        batch_predictions = batch_predictions.to("cpu")

        if return_predictions:
            predictions = torch.cat([predictions, batch_predictions])

    if compute_metric:
        eval_metric = metric.compute()
        if len(eval_metric) > 1:
            eval_metric["combined_score"] = np.mean(list(eval_metric.values())).item()

    return {"predictions": predictions, "eval_metric": eval_metric}

def get_best_checkpoint_path(base_dir, task, num_checkpoints_to_merge=1):
    best_accuracy = -float("inf")
    best_checkpoint_path = None
    best_checkpoint = None

    # Explore all directories in the given structure
    for root, _, files in os.walk(base_dir):
        if task in root:
            # Filter out the JSON files following the naming convention
            json_files = [f for f in files if f.startswith("all_results_step_") and f.endswith(".json")]

            for json_file in json_files:
                json_path = os.path.join(root, json_file)

                # Read the eval accuracy from the JSON file
                with open(json_path, "r") as f:
                    results = json.load(f)
                    eval_accuracy = results.get(TASK_TO_METRIC[task], 0)

                    # Extract step number from the file name (e.g., all_results_step_{i}.json)
                    step_number = int(json_file.split("_")[3].split(".")[0])

                    # Update if a higher eval_accuracy is found
                    if eval_accuracy > best_accuracy:
                        best_accuracy = eval_accuracy

                        # Construct the corresponding checkpoint folder path
                        checkpoint = step_number
                        if os.path.exists(os.path.join(root,"model_checkpoints", str(checkpoint))):
                            best_checkpoint_path, best_checkpoint = root, checkpoint

    checkpoint_list = [best_checkpoint]
    if num_checkpoints_to_merge > 1:
        ckpts = list(os.listdir(best_checkpoint_path))
        ckpts = [int(ckpt) for ckpt in ckpts if int(ckpt) <= int(best_checkpoint)]
        ckpts.sort()

        checkpoint_list = ckpts if len(ckpts) < num_checkpoints_to_merge else ckpts[-num_checkpoints_to_merge:]

    return best_checkpoint_path, checkpoint_list

def save_checkpoint(cfg, model, accelerator, completed_steps, model_checkpoint_dir):
    # time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Delete checkpoints with the lesser evaluation accuracy if there are too many
    if cfg.trainer.max_ckpt is not None and cfg.trainer.max_ckpt > 0 and os.path.isdir(model_checkpoint_dir):
        files = os.listdir(model_checkpoint_dir)
        iterations = [f for f in files if f.isdigit()]
        iterations.sort()

        # Remove files with the smallest iterations until the limit is met
        while iterations is not None and len(iterations) >= cfg.trainer.max_ckpt:
            file_to_remove = iterations.pop(0)
            shutil.rmtree(os.path.join(model_checkpoint_dir, str(file_to_remove)))
            print(f"Deleted old model checkpoint {file_to_remove} due to limit " f"(max_ckpt = {cfg.trainer.max_ckpt})")

    # Save the checkpoint
    if accelerator.distributed_type is DistributedType.DEEPSPEED:
        model.save_checkpoint(model_checkpoint_dir, tag=completed_steps)
    else:
        path = os.path.join(model_checkpoint_dir, str(completed_steps))
        os.makedirs(path, exist_ok=True)
        torch.save(
            model.state_dict(),
            os.path.join(path, "state_dict.pt"),
        )

def get_config(base_path):
    local_logs_dir = Path(__file__).parent.parent / 'src' / 'neobert' / 'runs' / 'logs'
    """extract configuration from the base pretrained model"""
    cfg_path = os.path.join(base_path,"config.yaml")
    cfg = OmegaConf.load(cfg_path)
    return cfg

def trainer(cfg: DictConfig):

    

    model_dir = os.path.join(cfg.model.pretrained_checkpoint_dir, "glue", str(cfg.task))
    os.makedirs(model_dir, exist_ok=True)

    model_checkpoint_dir = os.path.join(model_dir, "model_checkpoints")
    os.makedirs(model_checkpoint_dir, exist_ok=True)
    # Accelerator object
    project_config = ProjectConfiguration(
        model_dir,
        automatic_checkpoint_naming=False,
    )
    accelerator = Accelerator(
        log_with="wandb",
        mixed_precision="no" if cfg.trainer.mixed_precision == "fp32" else cfg.trainer.mixed_precision,
        project_config=project_config,
    )
    

    # Initialise the wandb run and pass wandb parameters

    
    base_name = f"finetuning: {cfg.task}, alpha: {cfg.model.loss.cost_based_loss_alpha_end:.1e},lb: {cfg.model.loss.load_balancing_loss_coeff:1e}"
            
    if accelerator.is_main_process:
        time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        wandb_name = base_name + "_" + time_str

    accelerator.init_trackers(
        project_name=cfg.wandb.project,
        init_kwargs={
            "wandb": {
                "name": wandb_name,
                "entity": cfg.wandb.entity,
                "config": OmegaConf.to_container(cfg) | {"distributed_type": accelerator.distributed_type},
                "tags": cfg.wandb.tags,
                "dir": model_dir,
                "mode": cfg.wandb.mode,
                "resume": cfg.wandb.resume,
            }
        },
    )
 

    
    set_seed(int(cfg.seed))

    # Enable TF32 on matmul and on cuDNN
    torch.backends.cuda.matmul.allow_tf32 = cfg.trainer.tf32
    torch.backends.cudnn.allow_tf32 = cfg.trainer.tf32

    # Handle the repository creation
    # if accelerator.is_main_process:
    #     if os.path.isdir(cfg.trainer.dir):
    #         for file in os.listdir(cfg.trainer.dir):
    #             if os.path.isfile(os.path.join(cfg.trainer.dir, str(file))):
    #                 os.remove(os.path.join(cfg.trainer.dir, str(file)))
    #     os.makedirs(cfg.trainer.dir, exist_ok=True)
    # accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        if os.path.isdir(model_dir):
            for file in os.listdir(model_dir):
                if os.path.isfile(os.path.join(model_dir, str(file))):
                    os.remove(os.path.join(model_dir, str(file)))
        os.makedirs(model_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    

    flash_attention = cfg.flash_attention if "flash_attention" in cfg.keys() else True
    if cfg.model.from_hub:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.name,
            use_fast=True,
            revision="main",
            trust_remote_code=True,
        )
    else:
        pretrained_config_path = os.path.join(cfg.model.pretrained_checkpoint_dir, "config.yaml")
        model_pretraining_config = OmegaConf.load(pretrained_config_path)
        model_pretraining_config.model.flash_attention = flash_attention
        tokenizer = get_tokenizer(**model_pretraining_config.tokenizer)

    print("Loading metric...")
    # Get the metric function
    if cfg.task in ("multirc", "record"):
        metric = evaluate.load("accuracy", experiment_id=cfg.id)
    elif cfg.task == "snli":
        metric = evaluate.load(cfg.meta_task, "mnli", experiment_id=cfg.id)
    elif cfg.task == "allnli":
        metric = evaluate.load(cfg.meta_task, "wnli", experiment_id=cfg.id)
    else:
        metric = evaluate.load(cfg.meta_task, cfg.task, experiment_id=cfg.id)

    # Load additional metric for the mismatched validation set of mnli
    if cfg.task == "mnli":
        mm_metric = evaluate.load(cfg.meta_task, "mnli_mismatched", experiment_id=cfg.id)

    # def compute_metrics(p: EvalPrediction):
    #     preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    #     preds = np.squeeze(preds) if is_regression else np.argmax(preds, axis=1)
    #     result = metric.compute(predictions=preds, references=p.label_ids)
    #     if len(result) > 1:
    #         result["combined_score"] = np.mean(list(result.values())).item()
    #     return result

    # Loading the dataset
    print("Loading dataset...")
    if cfg.task == "snli":
        raw_datasets = load_dataset("stanfordnlp/snli")
        raw_datasets = raw_datasets.filter(lambda example: example["label"] != -1)
    elif cfg.task == "allnli":
        raw_datasets = load_dataset("sentence-transformers/all-nli", name="pair-class")

        def collapse_classes(examples):
            examples["label"] = [1 if label == 2 else label for label in examples["label"]]
            return examples

        raw_datasets.map(collapse_classes, batched=True, desc="Collapsing classes into entailment and not entailment.")

    elif cfg.meta_task == "glue":
        raw_datasets = load_dataset("glue", cfg.task)
    else:
        raw_datasets = load_dataset("json", data_dir=os.path.join(os.environ["HF_DATASETS_CACHE"], "super_glue", cfg.task))

    # Split between train and validation for datasets that don't have it natively
    if cfg.task in ("axb", "axg"):
        tmp = raw_datasets["train"].train_test_split(test_size=0.1)
        raw_datasets["train"] = tmp["train"]
        raw_datasets["validation"] = tmp["test"]

    # Preprocessing the datasets
    mapping = partial(process_function, tokenizer=tokenizer, cfg=cfg)
    with accelerator.main_process_first():
        processed_datasets = raw_datasets.map(
            mapping,
            batched=True,
            remove_columns=raw_datasets["train"].column_names,
            desc="Preprocessing the dataset",
        )

    is_regression = cfg.task == "stsb"
    if not is_regression:
        processed_datasets = processed_datasets.cast_column("labels", ClassLabel(names=processed_datasets["train"].unique("labels")))

    train_dataset = processed_datasets["train"]
    eval_dataset = processed_datasets["validation_matched" if cfg.task == "mnli" else ("dev" if cfg.task == "allnli" else "validation")]

    if cfg.task == "mnli":
        mm_eval_dataset = processed_datasets["validation_mismatched"]

    # Labels
    if not is_regression:
        label_list = train_dataset.features["labels"].names
        num_labels = len(label_list)
    else:
        num_labels = 1

    # Log a few random samples from the training set:
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")
    # Log a few random samples from the evaluation set:
    for index in random.sample(range(len(eval_dataset)), 3):
        logger.info(f"Sample {index} of the evaluation set: {eval_dataset[index]}.")

    # DataLoaders creation:
    #data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    data_collator = DataCollatorWithPadding(tokenizer, max_length=cfg.tokenizer.max_length, padding="max_length")

    # Get the dtype for the pad_mask (so attention mask has correct dtype for mixed precision)
    dtype_pad_mask = torch.float32
    if accelerator.mixed_precision == "fp16":
        dtype_pad_mask = torch.float16
    elif accelerator.mixed_precision == "bf16":
        dtype_pad_mask = torch.bfloat16

    def collate_fn(batch):
        batch = data_collator(batch)
        # Convert attention_mask to pad mask expected by model (0 -> -inf, 1 -> 0.0)
        batch["attention_mask"] = torch.where(batch["attention_mask"] == 1, float(0.0), float("-inf")).type(dtype_pad_mask)
        return batch

    train_dataloader = DataLoader(train_dataset, shuffle=True, collate_fn=collate_fn, batch_size=cfg.trainer.train_batch_size)
    eval_dataloader = DataLoader(eval_dataset, collate_fn=collate_fn, batch_size=cfg.trainer.eval_batch_size)
    if cfg.task == "mnli":
        mm_eval_dataloader = DataLoader(mm_eval_dataset, collate_fn=collate_fn, batch_size=cfg.trainer.eval_batch_size)

    # Model
    # NOTE: specialised heads (classification heads) are attached to the backbone here:
    #  - If loading from the Hub, AutoModelForSequenceClassification provides a ready-made classification head.
    #  - For some models (e.g. masked-LM variants) one could load the base LM and wrap/replace its head (see commented example).
    #  - If using the local implementation, NeoBERTForSequenceClassification constructs the backbone and adds the classification head in its __init__.
    # When loading pretrained weights later we call load_state_dict(..., strict=False) so classifier/head weights can be (re)initialized if they don't match.
    if cfg.model.from_hub:
        config = AutoConfig.from_pretrained(
            cfg.model.name,
            num_labels=num_labels,
            finetuning_task=cfg.task,
            revision="main",
            trust_remote_code=True,
        )
        if "nomic" in cfg.model.name:
            base_model = AutoModelForMaskedLM.from_pretrained(
                cfg.model.name,
                from_tf=False,
                config=config,
                revision="main",
                trust_remote_code=True,
                ignore_mismatched_sizes=False,
            )
            #model = NomicBERTForSequenceClassification(
            #     config,
            #     base_model.bert,
            #     num_labels=num_labels,
            #     classifier_dropout=cfg.model.classifier_dropout,
            #     classifier_init_range=cfg.model.classifier_init_range,
            # )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg.model.name,
                from_tf=False,
                config=config,
                revision="main",
                trust_remote_code=True,
                ignore_mismatched_sizes=False,
            )
    else:
        model = NeoBERTForSequenceClassification(
            NeoBERTConfig(**model_pretraining_config.model, **model_pretraining_config.tokenizer),
            num_labels=num_labels,
            classifier_dropout=cfg.model.classifier_dropout,
            classifier_init_range=cfg.model.classifier_init_range,
        )
        cfg_pretrained = get_config(cfg.model.pretrained_checkpoint_dir)
        # update the cfg_pretrained with cfg values that might have changed for finetuning

        cfg_pretrained.model.loss.cost_based_loss_alpha_end = cfg.model.loss.cost_based_loss_alpha_end
        cfg_pretrained.model.loss.cost_based_loss_epsilon = cfg.model.loss.cost_based_loss_epsilon
        cfg_pretrained.model.loss.denominator_exponent = cfg.model.loss.denominator_exponent
        cfg_pretrained.model.loss.load_balancing_loss_coeff = cfg.model.loss.load_balancing_loss_coeff
        cfg_pretrained.model.loss.disable_task_performance_scaling = cfg.model.loss.disable_task_performance_scaling
    
        training_metrics_dict={}
        eval_metrics_dict={}
        analysistraining = AnalysisFinetuning(cfg_pretrained, accelerator)
        
    if cfg.model.transfer_from_task:
        task_to_transfer_from = TASK_TO_TRANSFER_FROM.get(cfg.task, None)
        if not task_to_transfer_from:
            raise ValueError(f"Task to transfer from for {cfg.task} is not set.")
        cfg.model.pretrained_checkpoint_dir, checkpoint_list = get_best_checkpoint_path(
            os.path.join(cfg.model.pretrained_checkpoint_dir,"glue",task_to_transfer_from), task_to_transfer_from
        )
        cfg.model.pretrained_checkpoint = checkpoint_list[-1]
        logger.info(f"Transfering from: {cfg.model.pretrained_checkpoint_dir}, {cfg.model.pretrained_checkpoint}")
        if not cfg.model.pretrained_checkpoint_dir or not cfg.model.pretrained_checkpoint:
            raise ValueError("Unable to retrieve checkpoint to transfer from.")

    else:
        pass
        # cfg.model.pretrained_checkpoint_dir = os.path.join(cfg.model.pretrained_checkpoint_dir, "model_checkpoints")

    if not cfg.model.from_hub: 
        state_dict_path = os.path.join(cfg.model.pretrained_checkpoint_dir, "model_checkpoints",str(cfg.model.pretrained_checkpoint),"state_dict.pt")
        neobert_state_dict = torch.load(state_dict_path, map_location="cpu")#load to cpu before training

        # Fix keys: strip "_orig_mod." if present
        new_state_dict = {}
        for k, v in neobert_state_dict.items():
            if k.startswith("_orig_mod."):
                new_state_dict[k[len("_orig_mod."):]] = v
            if "decoder" in k: # skip decoder weights from the LM head
                continue
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict, strict=False)#strict False to ignore missing keys for classifier and randomly initialise the classifier weights

        if cfg.model.random_init_model:
            model = NeoBERTForSequenceClassification(
            NeoBERTConfig(**model_pretraining_config.model, **model_pretraining_config.tokenizer),
            num_labels=num_labels,
            classifier_dropout=cfg.model.classifier_dropout,
            classifier_init_range=cfg.model.classifier_init_range,
        )
            
        #save the LM head as well to be able to test how the model keeps faring on MLM task after finetuning
        # this is using deepseed
        # try:
        #     model = load_state_dict_from_zero_checkpoint(
        #         model, cfg.model.pretrained_checkpoint_dir, tag=str(cfg.model.pretrained_checkpoint)
        #     )
        # except FileNotFoundError:
        #     state_dict = torch.load(
        #         os.path.join(cfg.model.pretrained_checkpoint_dir, str(cfg.model.pretrained_checkpoint), "state_dict.pt")
        #     )
        #     state_dict = {k: v for k, v in state_dict.items() if "classifier" not in k}
        #     model.load_state_dict(state_dict, strict=False)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.optimizer.hparams.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, **cfg.optimizer.hparams)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.trainer.gradient_accumulation_steps)
    if cfg.trainer.max_steps is None:
        cfg.trainer.max_steps = cfg.trainer.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    if cfg.scheduler.warmup_percent is not None:
        if cfg.scheduler.warmup_steps is not None:
            UserWarning("Overrinding number of warmup steps based on warmup percentage.")
        cfg.scheduler.warmup_steps = math.ceil(cfg.trainer.max_steps / 100 * cfg.scheduler.warmup_percent)
    if cfg.scheduler.decay_percent is not None:
        if cfg.scheduler.decay_steps is not None:
            UserWarning("Overrinding number of decay steps based on decay percentage.")
        cfg.scheduler.decay_steps = math.ceil(cfg.trainer.max_steps / 100 * cfg.scheduler.decay_percent)

    # cfg.scheduler.warmup_steps = 50
    # cfg.scheduler.decay_steps = 100
    
    scheduler = get_scheduler(optimizer=optimizer, lr=cfg.optimizer.hparams.lr, **cfg.scheduler)

    

    print(" scheduler decay steps:", cfg.scheduler.decay_steps)

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, scheduler
    )

    print("Number of batches per epoch seen by this process:", len(train_dataloader))
    print("Gradient accumulation steps:", cfg.trainer.gradient_accumulation_steps)
    

    if cfg.task == "mnli":
        mm_eval_dataloader = accelerator.prepare(mm_eval_dataloader)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.trainer.gradient_accumulation_steps)
    if overrode_max_train_steps:
        cfg.trainer.max_steps = cfg.trainer.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    cfg.trainer.num_train_epochs = math.ceil(cfg.trainer.max_steps / num_update_steps_per_epoch)
    print(" max train steps:", cfg.trainer.max_steps)
    print(" warmup steps:", cfg.scheduler.warmup_steps)
    print(" decay steps:", cfg.scheduler.decay_steps)

    # Overwrite the number of steps performed between evaluation based on the dataset size.
    cfg.trainer.eval_steps = min(cfg.trainer.eval_steps, len(train_dataset) // cfg.trainer.train_batch_size)

    # To keep the last n checkpoints before the best model and do k cycles before early stopping, we save the last k+n models
    if cfg.trainer.max_ckpt is not None and cfg.trainer.max_ckpt > 0 and cfg.trainer.early_stopping > 0:
        cfg.trainer.max_ckpt += cfg.trainer.early_stopping

    # Get loss function
    if not is_regression:
        loss_fct = CrossEntropyLoss()
    else:
        loss_fct = MSELoss()

    # Train!
    total_batch_size = cfg.trainer.train_batch_size * accelerator.num_processes * cfg.trainer.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Task = {cfg.task}")
    logger.info(f"  Num train examples = {len(train_dataset)}")
    logger.info(f"  Num eval examples = {len(eval_dataset)}")
    logger.info(f"  Num epochs = {cfg.trainer.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {cfg.trainer.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Learning rate = {cfg.optimizer.hparams.lr}")
    logger.info(f"  Gradient accumulation steps = {cfg.trainer.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {cfg.trainer.max_steps}")
    logger.info(f"  Evaluation steps = {cfg.trainer.eval_steps}")
    logger.info(f"  Early stopping cycles = {cfg.trainer.early_stopping}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(cfg.trainer.max_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0
    # Potentially load in the weights and states from a previous save
    if cfg.trainer.resume_from_checkpoint:
        if cfg.trainer.resume_from_checkpoint is not None or cfg.trainer.resume_from_checkpoint != "":
            accelerator.print(f"Resumed from checkpoint: {cfg.trainer.checkpoint_dir}")
            accelerator.load_state(cfg.trainer.checkpoint_dir)
            path = os.path.basename(cfg.trainer.checkpoint_dir)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[-1]  # Sorts folders by date modified, most recent checkpoint is the last
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = int(training_difference.replace("step_", "")) * cfg.trainer.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            resume_step -= starting_epoch * len(train_dataloader)
            completed_steps = resume_step // cfg.gradient_accumulation_step

    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)

    results = {}

    total_loss = 0

    early_stop = False
    prev_accuracy = 0
    early_stopping_counter = 1

    train_test_metric_dict = {}
    prev_lr=0

    for epoch in range(starting_epoch, cfg.trainer.num_train_epochs):
        for batch in train_dataloader:

            model_output = model(batch["input_ids"], batch["attention_mask"], output_expert_usage_loss=True,output_router_logits=True)
            logits = model_output["logits"]
            # logits = model(batch["input_ids"], batch["attention_mask"])["logits"]

            if not is_regression:
                loss = loss_fct(logits.view(-1, num_labels), batch["labels"].view(-1))
            else:
                if num_labels == 1:
                    loss = loss_fct(logits.squeeze(), batch["labels"].squeeze())
                else:
                    loss = loss_fct(logits, batch["labels"])
            
            if cfg.model.use_mop_loss:
                loss,task_loss,expert_loss, load_balancing_loss, cost_based_loss_alpha = general_mop_loss_fn_balanced(loss, model_output['router_logits'],model_output['expert_usage_loss'], cfg_pretrained, batch)


            for input_sequence in batch["input_ids"]:
                input_sequence_str = tokenizer.decode(input_sequence, skip_special_tokens=True)
                # print("Input sequence:", input_sequence_str)
                # print("Task loss:", task_loss)
                # print("Expert loss:", expert_loss)
                # print("Load balancing loss:", load_balancing_loss)
                # print("")
                

            # Compute train accuracy
            predictions = logits.argmax(dim=-1) if not is_regression else (logits.squeeze() if logits.size() != torch.Size([1]) else logits)
            predictions, references = accelerator.gather((predictions, batch["labels"]))

            # print(logits, loss)

            metric.add_batch(
                predictions=predictions,
                references=references,
            )
            

            

            accelerator.backward(loss)

            grad_norm = (sum([p.grad.norm(2) ** 2 for p in model.parameters() if p.grad is not None]) ** 0.5).item()
            grad_norm_per_param = grad_norm / (sum(p.numel() for p in model.parameters() if p.grad is not None))

                        # plot gradients of the gates and of the experts
            gate_grad_norm = 0.0
            expert_grad_norm = 0.0
            embedding_grad_norm = 0.0
            attention_grad_norm = 0.0
            decoder_grad_norm = 0.0
            head_grad_norm = 0.0


            num_gate_params = 0.0
            num_expert_params = 0.0
            num_embedding_params = 0.0
            num_attention_params = 0.0
            num_decoder_params = 0.0
            num_head_params = 0.0
            



            for name, param in model.named_parameters():
                # print(name)
                if param.grad is not None:
                    if "gate" in name:
                        gate_grad_norm += param.grad.norm(2).item() ** 2
                        num_gate_params += param.numel()

                    if "experts" in name:
                        expert_grad_norm += param.grad.norm(2).item() ** 2
                        num_expert_params += param.numel()
                        # print(num_expert_params)
                    #if "model.encoder" in name or "decoder" in name or "model.positional_embedding" in name:
                    if "model.encoder" in name or "model.positional_embedding" in name:    
                        embedding_grad_norm += param.grad.norm(2).item() ** 2
                        num_embedding_params += param.numel()
                    #if "model.encoder" in name or "decoder" in name or "model.positional_embedding" in name:
                    if "decoder" in name:
                        decoder_grad_norm += param.grad.norm(2).item() ** 2
                        num_decoder_params += param.numel()
                    if "qkv" in name or "wo" in name:
                        attention_grad_norm  += param.grad.norm(2).item() ** 2
                        num_attention_params += param.numel()
                    if "dense" in name or "classifier" in name:
                        head_grad_norm  += param.grad.norm(2).item() ** 2
                        num_head_params += param.numel()
                    

            

            total_num_params = num_gate_params + num_expert_params + num_embedding_params + num_attention_params+ num_decoder_params + num_head_params
            total_grads = (gate_grad_norm + expert_grad_norm + embedding_grad_norm + attention_grad_norm + decoder_grad_norm + head_grad_norm) ** 0.5
            
            training_metrics_dict["train/rel_prop_gate_grad_norm"] = (gate_grad_norm ** 0.5)/total_grads * (total_num_params / num_gate_params)if num_gate_params !=0 else 0
            training_metrics_dict["train/rel_prop_expert_grad_norm"] = (expert_grad_norm ** 0.5)/total_grads * (total_num_params / num_expert_params)if num_expert_params !=0 else 0
            training_metrics_dict["train/rel_prop_embedding_grad_norm"] = (embedding_grad_norm ** 0.5)/total_grads * (total_num_params / num_embedding_params)if num_embedding_params !=0 else 0
            training_metrics_dict["train/rel_prop_attention_grad_norm"] = (attention_grad_norm ** 0.5)/total_grads * (total_num_params / num_attention_params)if num_attention_params !=0 else 0
            training_metrics_dict["train/abs_embedding_grad_norm"] = (embedding_grad_norm ** 0.5)
            training_metrics_dict["train/abs_attention_grad_norm"] = (attention_grad_norm ** 0.5)
            training_metrics_dict["train/abs_decoder_grad_norm"] = (decoder_grad_norm ** 0.5)
            training_metrics_dict["train/abs_head_grad_norm"] = (head_grad_norm ** 0.5)

            training_metrics_dict["train/prop_decoder_grad_norm"] = (decoder_grad_norm ** 0.5)/total_grads
            training_metrics_dict["train/prop_expert_grad_norm"] = (expert_grad_norm ** 0.5)/total_grads
            training_metrics_dict["train/prop_embedding_grad_norm"] = (embedding_grad_norm ** 0.5)/total_grads
            training_metrics_dict["train/prop_gate_grad_norm"] = (gate_grad_norm ** 0.5)/total_grads 
            training_metrics_dict["train/prop_attention_grad_norm"] = (attention_grad_norm ** 0.5)/total_grads
            training_metrics_dict["train/prop_head_grad_norm"] = (head_grad_norm ** 0.5)/total_grads


            optimizer.step()
            scheduler.step()

            progress_bar.update(1)
            completed_steps += 1

            # We keep track of the loss at each epoch
            total_loss += loss.item()
                #here they are not total losses

            if cfg.model.use_mop_loss:
                training_metrics_dict.update({
                    "task_loss": task_loss,
                    "expert_loss":expert_loss,
                    "load_balancing_loss": load_balancing_loss,
                    "cost_based_loss_alpha": cost_based_loss_alpha,
                })

            analysistraining(batch, model_output, eval_step=None, training_step=completed_steps, metrics_dict=training_metrics_dict, is_regression=is_regression, num_labels=num_labels, training=True, eval_dataloader=None)
            

            

            # Run evaluation
            if completed_steps % min(cfg.trainer.eval_steps, len(train_dataloader) * cfg.trainer.train_batch_size // 10) == 0:
            # if completed_steps % 10 == 0:
            
            
                # Helper — unwrap Accelerate wrapper if present
                real_sched = scheduler.scheduler if hasattr(scheduler, "scheduler") else scheduler

                # for k in dir(real_sched):
                #     if not k.startswith("_"):
                #         try:
                #             print(f"{k}: {getattr(real_sched, k)}")
                #         except Exception:
                #             pass
                
                
                print(dir(real_sched))
                print("scheduler state dict:", real_sched.state_dict())

                print("logits:", logits)
                print("input_ids:", batch["input_ids"])
                print("attention_mask:", batch["attention_mask"])
                print("loss:", loss.item())

                

                

                # ---- Debug info ----
                print(f"\n[Step {completed_steps}]")
                print(f"  Global step: {real_sched.last_epoch}")
                if hasattr(real_sched, "_milestones"):
                    print(f"  Milestones: {real_sched._milestones}")
                print(f"  Current LR: {optimizer.param_groups[0]['lr']:.6f}")

                # ---- Decay rate estimation ----
                lrs = [pg["lr"] for pg in optimizer.param_groups]
                print(f"Step {completed_steps} | Current LR {lrs[0]:.8f}")

                if completed_steps > 0:
                    decay_rate = prev_lr - lrs[0]
                    print(f"  Approx instantaneous decay rate: {decay_rate:.8e}")

                prev_lr = lrs[0]

                train_metric = metric.compute()
                if len(train_metric) > 1:
                    train_metric["combined_score"] = np.mean(list(train_metric.values())).item()

                model.eval()
                eval_metric = get_evaluation(
                    model=model,
                    dataloader=eval_dataloader,
                    accelerator=accelerator,
                    metric=metric,
                    dtype_pad_mask=dtype_pad_mask,
                    is_regression=is_regression,
                    return_predictions=False,
                    flash_attention=flash_attention,
                    metrics_dict=eval_metrics_dict,
                    analysistraining=analysistraining,
                    num_labels=num_labels,
                    training_step=completed_steps,
                )["eval_metric"]

                print("eval metric:", eval_metric)

                logger.info(f"step {completed_steps} eval metric: {eval_metric}")
                logger.info(f"step {completed_steps} train metric: {train_metric}")
                logger.info(f"step {completed_steps} train loss: {total_loss / completed_steps}")

                if cfg.task == "mnli":
                    # Evaluation on matched MNLI
                    results["accuracy"] = eval_metric["accuracy"]

                    # Evaluation on mismatched MNLI
                    mm_eval_metric = get_evaluation(
                        model=model,
                        dataloader=mm_eval_dataloader,
                        accelerator=accelerator,
                        metric=mm_metric,
                        dtype_pad_mask=dtype_pad_mask,
                        is_regression=is_regression,
                        return_predictions=False,
                        flash_attention=flash_attention,
                        metrics_dict=eval_metrics_dict,
                        analysistraining=analysistraining,
                        num_labels=num_labels,
                        training_step=completed_steps,
                    )["eval_metric"]
                    results["accuracy_mm"] = mm_eval_metric["accuracy"]

                    res_mm = results["accuracy_mm"]
                    logger.info(f"step {completed_steps} eval metric mismatched: {res_mm}")

                # #here they are not total losses
                # if cfg.model.use_mop_loss:
                #     metrics_dict.update({
                #         "task_loss": task_loss,
                #         "expert_loss":expert_loss,
                #         "load_balancing_loss": load_balancing_loss,
                #         "cost_based_loss_alpha": cost_based_loss_alpha,
                #     })
                
            
                eval_metrics_dict.update({
                        "eval_metric": eval_metric if cfg.task != "mnli" else results,
                        "train_metric": train_metric,
                        "train_loss": total_loss / completed_steps,
                        "epoch": epoch,
                        "step": completed_steps,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "train/grad_norm": grad_norm_per_param,

                    })
                
                accelerator.log(eval_metrics_dict, step=completed_steps)

                # accelerator.log(
                #     {
                #         "eval_metric": eval_metric if cfg.task != "mnli" else results,
                #         "train_metric": train_metric,
                #         "train_loss": total_loss / completed_steps,
                #         "task_loss": task_loss/ completed_steps,
                #         "expert_loss":expert_loss/ completed_steps,
                #         "load_balancing_loss": load_balancing_loss / completed_steps,
                #         "epoch": epoch,
                #         "step": completed_steps,
                #         "learning_rate": optimizer.param_groups[0]["lr"],
                #         "train/grad_norm": grad_norm_per_param,
                #     },
                #     step=completed_steps,
                # )

                all_results = {f"eval_{k}": v for k, v in eval_metric.items()}
                if cfg.task == "mnli":
                    all_results = {f"eval_{k}": v for k, v in results.items()}

                # with open(os.path.join(cfg.trainer.dir, f"all_results_step_{completed_steps}.json"), "w") as f:
                #     print("dumping in", os.path.join(cfg.trainer.dir, f"all_results_step_{completed_steps}.json"))
                #     json.dump(all_results, f)
                with open(os.path.join(model_dir, f"all_results_step_{completed_steps}.json"), "w") as f:
                    print("dumping in", os.path.join(model_dir, f"all_results_step_{completed_steps}.json"))
                    json.dump(all_results, f)

                curr_accuracy = list(eval_metric.values())[0]

                # Update early stopping counter
                if curr_accuracy > prev_accuracy:
                    prev_accuracy = curr_accuracy
                    early_stopping_counter = 0

                else:
                    early_stopping_counter += 1

                if cfg.trainer.early_stopping > 0 and early_stopping_counter >= cfg.trainer.early_stopping:
                    print(
                        f"Evaluation accuracy has not improved in {cfg.trainer.early_stopping} cycles of {cfg.trainer.eval_steps} evaluation steps, stopping the training."
                    )
                    early_stop = True

                # Save model checkpoint
                if cfg.trainer.max_ckpt != 0:
                    save_checkpoint(cfg, model, accelerator, completed_steps, model_checkpoint_dir)

                model.train()

            if completed_steps >= cfg.trainer.max_steps or early_stop:
                break

            # Reset the gradient
            optimizer.zero_grad()

        if completed_steps >= cfg.trainer.max_steps or early_stop:
            break

    accelerator.end_training()

    # all_results = {f"eval_{k}": v for k, v in eval_metric.items()}
    # if cfg.task == "mnli":
    #     all_results = {f"eval_{k}": v for k, v in results.items()}

    # # with open(os.path.join(cfg.trainer.dir, "all_results.json"), "w") as f:
    # #     json.dump(all_results, f)
    # with open(os.path.join(model_dir, "all_results.json"), "w") as f:
    #     json.dump(all_results, f)
    #         break

    # accelerator.end_training()

    all_results = {f"eval_{k}": v for k, v in eval_metric.items()}
    if cfg.task == "mnli":
        all_results = {f"eval_{k}": v for k, v in results.items()}

    # with open(os.path.join(cfg.trainer.dir, "all_results.json"), "w") as f:
    #     json.dump(all_results, f)
    with open(os.path.join(model_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f)

# torch.Size([8, 64]) for batch["input_ids"] means:
#   - 8: batch size (number of sequences in the batch, usually = batch_size)
#   - 64: sequence length (number of tokens per sequence, usually = max_length or padding length)
#
# So, batch["input_ids"].shape == (batch_size, seq_len)

# freqs_cis is typically the rotary positional embedding frequency tensor.
# Its shape is usually (seq_len, rotary_dim), where:
#   - seq_len: sequence length (should match input sequence length)
#   - rotary_dim: the number of rotary dimensions (often half the hidden size per attention head, e.g., head_dim // 2)
#
# So, freqs_cis.shape == (seq_len, rotary_dim)
# This tensor is used to apply rotary positional embeddings to the query/key tensors in attention.
# The assertion error you saw means that the sequence length in your batch did not match the first dimension of freqs_cis.
# Padding all batches to a fixed max_length ensures this shape match.


