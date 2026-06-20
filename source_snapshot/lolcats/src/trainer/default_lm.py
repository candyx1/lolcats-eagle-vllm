"""
Default trainer class for training models
"""
from collections import OrderedDict
from contextlib import nullcontext
import time
import os

from os.path import join
from argparse import ArgumentParser
from tqdm import tqdm

import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from .optim import get_optimizer, get_scheduler
from .utils import decode_samples

from src.router.action_templates import DEFAULT_ACTIONS
from src.router.feature_extractor import (
    build_preference_tensor,
    extract_router_features_from_batch,
)
from src.router.hybrid_objective import (
    compute_action_cost_penalty,
    compute_runtime_reward,
)
from src.router.hybrid_router import (
    PreferenceConditionedRouter,
)
from src.router.replay_logger import ReplayLogger

def set_runtime_hybrid_cfg(model, cfg):
    visited = set()
    m = model

    while True:
        if id(m) in visited:
            break
        visited.add(id(m))

        if hasattr(m, "get_runtime_hybrid_cfg") and hasattr(m, "layers"):
            setattr(m, "_runtime_hybrid_cfg", cfg)
            print("[set_runtime_hybrid_cfg] attached to:", type(m), cfg)
            return

        if hasattr(m, "module"):
            m = m.module
            continue

        if hasattr(m, "base_model"):
            m = m.base_model
            continue

        if hasattr(m, "model"):
            m = m.model
            continue

        break

    raise RuntimeError("Could not find LolcatsLlamaModel to attach _runtime_hybrid_cfg")

class OurTrainer():
    """
    Basic parent trainer class. Defaults to language modeling. 
    -> Replacement for Hugging Face Trainer
    """
    def __init__(self,
                 model: nn.Module,
                 args: ArgumentParser,
                 train_loader: DataLoader,
                 eval_loader: DataLoader,
                 optimizer_and_scheduler: tuple[Optimizer, LRScheduler],
                 device: torch.device,
                 wandb,  # WandB object
                 checkpoint_suffix: str = None,
                 save_checkpoints: bool = True,
                 save_results: bool = True,
                 # Custom arguments
                 optimizer_args: dict = None,
                 lr_scheduler_args: dict = None,
                 greater_is_better: bool = False,
                 metric_for_best_model: str = 'eval/loss',
                 num_train_epochs: int = 30,
                 gradient_accumulation_steps: int = 20,
                 evaluation_strategy: str = 'steps',
                 load_best_model_at_end: bool = True,
                 logging_steps: int = 100,
                 max_steps: int = 10,
                 eval_steps: int = 100,
                 max_eval_batches: int = -1,
                 print_samples: bool = False,
                 initial_eval: bool = True,
                 num_save_ckpt_steps: int = 1000,
                 **kwargs: any):
        super().__init__()
        self.model = model
        self.step = 0  # Total steps taken
        self.grad_step = 0  # Total gradient updates
        self.compute_loss_backprop = False  # Whether we backprop in self.compute_loss

        def _arg(name: str, default):
            value = getattr(args, name, default)
            return default if value is None else value


        self.forced_action_idx = None
        self.enable_router = _arg("enable_router", True)
        self.enable_online_router = _arg("enable_online_router", True)
        self.router_update_in_eval = _arg("router_update_in_eval", False)
        self.router_greedy_after_warmup = _arg("router_greedy_after_warmup", False)
        self.router_warmup_steps = int(_arg("router_warmup_steps", 0))
        self.router_temperature = float(_arg("router_temperature", 1.5))
        self.router_entropy_coef = float(_arg("router_entropy_coef", 1e-3))
        self.lambda_latency = float(_arg("lambda_latency", 0.0))
        self.lambda_cost = float(_arg("router_lambda_cost", 0.1))
        self.router_quality_weight = float(_arg("router_quality_weight", 1.0))
        self.router_cost_weight = float(_arg("router_cost_weight", 0.1))
        self.router_latency_weight = float(_arg("router_latency_weight", 0.0))
        self.router_online_steps = 0
        self.router_updates_applied = 0
        self.router_actions = DEFAULT_ACTIONS
        router_hidden_dim = int(_arg("router_hidden_dim", 64))
        self.router = PreferenceConditionedRouter(
            feature_dim=4,
            num_actions=len(self.router_actions),
            hidden_dim=router_hidden_dim,
        ).to(device)
        router_lr = float(_arg("router_lr", 1e-3))
        self.router_optimizer = torch.optim.Adam(self.router.parameters(), lr=router_lr)
        self.router_baseline = 0.0
        self.router_checkpoint_path = _arg("router_checkpoint_path", None)
        self.router_save_path = _arg("router_save_path", None)
        self.router_replay_path = _arg("router_replay_path", None)
        self.router_replay_flush_interval = int(_arg("router_replay_flush_interval", 50))
        self.router_logger = (
            ReplayLogger(self.router_replay_path) if self.router_replay_path else None
        )
        if self.router_checkpoint_path:
            router_state = torch.load(self.router_checkpoint_path, map_location=device)
            if "model" in router_state:
                self.router.load_state_dict(router_state["model"], strict=True)
                if "optimizer" in router_state:
                    self.router_optimizer.load_state_dict(router_state["optimizer"])
                self.router_baseline = float(router_state.get("baseline", 0.0))
                self.router_online_steps = int(router_state.get("online_steps", 0))
                self.router_updates_applied = int(router_state.get("updates_applied", 0))
            else:
                self.router.load_state_dict(router_state, strict=True)
            print(f"-> Loaded router checkpoint from {self.router_checkpoint_path}")



        if optimizer_and_scheduler is None:
            assert optimizer_args is not None and lr_scheduler_args is not None
            self.optimizer = get_optimizer(model=self.model, **optimizer_args)
            self.scheduler = get_scheduler(optimizer=self.optimizer, **lr_scheduler_args)
        else:
            self.optimizer, self.scheduler = optimizer_and_scheduler
        try:
            self.scheduler_step_after_epoch = 'plateau' in args.lr_scheduler['lr_scheduler_type']
        except KeyError:
            self.scheduler_step_after_epoch = False

        # Dataloaders
        self.train_loader = train_loader

        self.eval_loader = eval_loader

        self.device = device
        self.wandb = wandb
        
        # Custom arguments
        self.metric_for_best_model = metric_for_best_model
        self.num_train_epochs = num_train_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.evaluation_strategy = evaluation_strategy
        self.greater_is_better = greater_is_better
        self.is_better = (lambda x, y: x > y if greater_is_better else x < y)
        self.load_best_model_at_end = load_best_model_at_end
        self.logging_steps = logging_steps
        self.max_steps = max_steps
        self.eval_steps = eval_steps
        self.max_eval_batches = max_eval_batches
        self.print_samples = print_samples
        self.initial_eval = initial_eval
        self.num_save_ckpt_steps = num_save_ckpt_steps

        # Saving metrics
        self.train_metrics = {'train/loss': None, 
                              'train/epoch': None, 
                              'train/step': None}
        self.eval_metrics = {metric_for_best_model: None}
        self.eval_metrics_by_step = {'eval_step': []}  # save all eval metrics
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        try:
            self.tokenizer = self.train_loader.dataset.tokenizer
        except AttributeError:
            self.tokenizer = None
            
        self.save_results = save_results
        self.results_path = None
        self.best_val_metric = 0 if greater_is_better else 1e10
        self.best_val_metric_epoch = 0
        self.best_val_metric_step = 0
        if save_checkpoints:  # Also initializes best_val_metrics
            self.init_checkpointing(args=args, checkpoint_suffix=checkpoint_suffix)

    def _build_router_prefs(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return build_preference_tensor(
            batch_size=batch_size,
            quality_weight=self.router_quality_weight,
            cost_weight=self.router_cost_weight,
            latency_weight=self.router_latency_weight,
            device=device,
        )

    def _should_update_router(self, model: nn.Module) -> bool:
        if not self.enable_router or not self.enable_online_router:
            return False
        if self.forced_action_idx is not None:
            return False
        if self.router_update_in_eval:
            return torch.is_grad_enabled()
        return model.training and torch.is_grad_enabled()

    def _select_router_action(
        self,
        batch_probs: torch.Tensor,
        update_router: bool,
    ) -> tuple[int, torch.Tensor | None, torch.distributions.Categorical | None]:
        if self.forced_action_idx is not None:
            return int(self.forced_action_idx), None, None

        dist = torch.distributions.Categorical(probs=batch_probs)
        if update_router:
            if self.router_online_steps < self.router_warmup_steps:
                action = dist.sample()
            elif self.router_greedy_after_warmup:
                action = batch_probs.argmax(dim=-1)
            else:
                action = dist.sample()
            return int(action.item()), action, dist

        return int(batch_probs.argmax(dim=-1).item()), None, None

    def _maybe_log_router_step(
        self,
        *,
        action_idx: int,
        cfg,
        features: torch.Tensor,
        prefs: torch.Tensor,
        batch_probs: torch.Tensor,
        loss: torch.Tensor,
        forward_ms: float,
        reward: float,
        router_loss_value: float,
        updated: bool,
    ) -> None:
        if self.router_logger is None:
            return
        record = {
            "step": int(self.router_online_steps),
            "updated": bool(updated),
            "action_idx": int(action_idx),
            "action_name": getattr(cfg, "name", f"action_{action_idx}"),
            "window_size": int(cfg.window_size),
            "mix_alpha": float(getattr(cfg, "mix_alpha", 0.5)),
            "preserve_softmax_layers": int(getattr(cfg, "preserve_softmax_layers", 0)),
            "mode": getattr(cfg, "mode", "balanced"),
            "loss": float(loss.detach().cpu()),
            "forward_ms": float(forward_ms),
            "reward": float(reward),
            "router_loss": float(router_loss_value),
            "baseline": float(self.router_baseline),
            "mean_features": features.mean(dim=0).detach().cpu().tolist(),
            "prefs": prefs[0].detach().cpu().tolist(),
            "batch_probs": batch_probs.squeeze(0).detach().cpu().tolist(),
        }
        self.router_logger.log(record)
        if self.router_online_steps % self.router_replay_flush_interval == 0:
            self.router_logger.flush()

    def save_router_state(self, save_path: str = None) -> str | None:
        save_path = save_path or self.router_save_path
        if save_path is None:
            return None
        save_dir = os.path.dirname(save_path)
        if save_dir != "":
            os.makedirs(save_dir, exist_ok=True)
        torch.save(
            {
                "model": self.router.state_dict(),
                "optimizer": self.router_optimizer.state_dict(),
                "baseline": float(self.router_baseline),
                "online_steps": int(self.router_online_steps),
                "updates_applied": int(self.router_updates_applied),
            },
            save_path,
        )
        print(f"-> Saved router checkpoint to {save_path}")
        return save_path

    def adapt_router_online(
        self,
        model: nn.Module,
        dataloader: DataLoader = None,
        max_batches: int = 50,
        save_router: bool = True,
    ) -> dict[any]:
        dataloader = self.eval_loader if dataloader is None else dataloader
        old_training = model.training
        old_eval_update = self.router_update_in_eval
        old_forced = self.forced_action_idx

        self.router_update_in_eval = True
        self.forced_action_idx = None
        model.eval()

        losses = []
        rewards = []
        latencies = []
        updates_before = self.router_updates_applied

        try:
            for i, batch in enumerate(dataloader):
                if i >= max_batches:
                    break
                with torch.enable_grad():
                    loss, info = self.compute___loss(model, batch, sample_idx=i)
                losses.append(float(loss.detach().cpu()))
                rewards.append(float(info["router_reward"]))
                latencies.append(float(info["forward_ms"]))
        finally:
            self.router_update_in_eval = old_eval_update
            self.forced_action_idx = old_forced
            if old_training:
                model.train()

        if self.router_logger is not None:
            self.router_logger.flush()
        if save_router:
            self.save_router_state()

        num_updates = self.router_updates_applied - updates_before
        summary = {
            "num_batches": len(losses),
            "num_updates": int(num_updates),
            "avg_loss": sum(losses) / len(losses) if losses else float("nan"),
            "avg_reward": sum(rewards) / len(rewards) if rewards else float("nan"),
            "avg_forward_ms": sum(latencies) / len(latencies) if latencies else float("nan"),
        }
        print("-> Online router adaptation summary:", summary)
        return summary


    def train(self) -> nn.Module:
        """
        Entire training run
        """
        model = self.model
        pbar = tqdm(range(self.num_train_epochs), leave=False, colour='white',
                    desc='Training')
        for ix, epoch in enumerate(pbar):
            model, early_stopping = self.train_step(model, epoch)
            if self.evaluation_strategy == 'epoch':
                _eval_metrics = self.eval_step(model, step=self.grad_step)
                print(f'Epoch {ix} metrics:', _eval_metrics)
            if early_stopping:
                break
                
        if self.load_best_model_at_end:  # Return best checkpoint
            try:
                state_dict = torch.load(self.best_val_checkpoint_path)['model_state_dict']
                model.load_state_dict(state_dict, strict=False)
                print(f'-> Loading best checkpoint from {self.best_val_checkpoint_path}')
            except FileNotFoundError as e:
                print(e)
                print('-> Returning most recent model instead')
        if self.router_logger is not None:
            self.router_logger.flush()
        if self.router_updates_applied > 0:
            self.save_router_state()
        return model            

    def train_step(self, model: nn.Module, epoch: int) -> nn.Module:
        """
        Training loop over one epoch
        """
        if self.gradient_accumulation_steps is None:
            accum_iter = 1
        else:
            accum_iter = self.gradient_accumulation_steps

        model.train()
        model.zero_grad()        
        pbar = tqdm(self.train_loader, leave=False, colour='blue',
                    desc=f'-> Training (epoch {epoch} / {self.num_train_epochs})')
        total_loss = 0
        eval_for_step = False

        # Initial eval
        if self.initial_eval:
            print('')
            print('-> Initial eval')
            self.compute_eval_metrics(model, step=self.grad_step)
        
        # model.to(self.device)
        
        for ix, data in enumerate(pbar):
            with torch.enable_grad():
                model.train()
                loss, train_metrics = self.compute___loss(
                    model, data, sample_idx=ix
                )
                loss = loss / accum_iter                    
            '''
            if not self.compute_loss_backprop:
                if loss.requires_grad:
                    with torch.autograd.set_detect_anomaly(True):
                        print("grad_enabled =", torch.is_grad_enabled())
                        print("model.training =", model.training)
                        print("loss.requires_grad =", loss.requires_grad)
                        print("loss.grad_fn =", loss.grad_fn)
                        loss.backward()
                else:
                    print("skip main backward: loss has no grad graph")
                                    #except Exception as e:
                        #    breakpoint()
            if (self.step + 1) % accum_iter == 0:  # and self.step != 0:
                self.optimizer.step()
                if not self.scheduler_step_after_epoch and self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()
                self.grad_step += 1
                if not self.compute_loss_backprop:
                    loss = loss.detach().cpu().item()

            self.step += 1
            '''
            did_main_backward = False

            if not self.compute_loss_backprop:
                if loss.requires_grad:
                    with torch.autograd.set_detect_anomaly(True):
                        loss.backward()
                    did_main_backward = True
                else:
                    print("skip main backward: loss has no grad graph")

            if (self.step + 1) % accum_iter == 0:
                if did_main_backward:
                    self.optimizer.step()
                    if not self.scheduler_step_after_epoch and self.scheduler is not None:
                        self.scheduler.step()
                self.optimizer.zero_grad()
                self.grad_step += 1
            if not isinstance(loss, float):
                total_loss += loss.item()
            else:
                total_loss += loss
            desc = f"Training epoch {epoch} | loss: {total_loss / (ix + 1):.3f} | lr: {self.optimizer.param_groups[0]['lr']:.5f}"
            desc += f' | gradient step: {self.grad_step}'
            for k, v in train_metrics.items():
                desc += f' | {k}: {v:.3f}'
            pbar.set_description(desc)

            # Logging
            if (self.grad_step) % (self.logging_steps):
                self.train_metrics['train/loss'] = loss.item() if not isinstance(loss, float) else loss
                self.train_metrics['train/epoch'] = epoch
                self.train_metrics['train/step'] = self.grad_step
                self.train_metrics['train/lr'] = self.optimizer.param_groups[0]['lr']
                for k, v in train_metrics.items():
                    self.train_metrics[f'train/{k}'] = v
                
                if self.wandb is not None:
                    self.wandb.log(self.train_metrics, step=self.grad_step)

            if self.evaluation_strategy == 'steps':
                if (self.grad_step % self.eval_steps == 0 and self.grad_step > 0 and not eval_for_step):
                    _eval_metrics = self.eval_step(model, step=self.grad_step)
                    print(f'Grad Step {self.grad_step} eval metrics:', _eval_metrics)
                    eval_for_step = True
                    model.train()  # Need to set back to train mode
                elif self.grad_step == 0 and self.num_save_ckpt_steps < 1000 and not eval_for_step:  # hack for micros
                    _eval_metrics = self.eval_step(model, step=self.grad_step)
                    print(f'Grad Step {self.grad_step} eval metrics:', _eval_metrics)
                    eval_for_step = True
                    model.train()  # Need to set back to train mode
                    
                elif self.grad_step % self.eval_steps == 0 and self.grad_step > 0 and eval_for_step:
                    pass
                else:
                    if self.grad_step > 0:
                        eval_for_step = False
            if self.grad_step == self.max_steps:
                early_stopping = True
                return model, early_stopping
                
        early_stopping = False
        return model, early_stopping

    def eval_step(self, model: nn.Module, step: int = None,
                  **kwargs: any) -> dict[any]:
        """
        Evaluation loop over one epoch
        """
        with torch.no_grad():
            self.eval_metrics = self.compute_eval_metrics(model, step=step, **kwargs)
            val_metric = self.eval_metrics[self.metric_for_best_model]

            # Save results
            if self.wandb is not None:  # log to WandB
                self.wandb.log(self.eval_metrics, step=self.grad_step)

            if self.results_path is not None:  # log to local file
                self.eval_metrics_by_step['eval_step'].append(step)
                for k, v in self.eval_metrics.items():
                    if k not in self.eval_metrics_by_step:
                        self.eval_metrics_by_step[k] = [v]
                    else:
                        self.eval_metrics_by_step[k].append(v)
                # Inefficient, but log for experiments results
                pd.DataFrame(self.eval_metrics_by_step).to_csv(self.results_path)

            # Save best metric and checkpoint
            if self.grad_step % self.eval_steps == 0:
                if self.is_better(val_metric, self.best_val_metric):
                    self.best_val_metric = val_metric
                    self.best_val_metric_step = self.grad_step
                    # model.cpu()
                    torch.save({
                        'model_state_dict': self.save_trainable_weights(model),
                        'step': self.grad_step, 
                        self.metric_for_best_model: val_metric
                    }, self.best_val_checkpoint_path)
                    print(f'\n-> Saved best model checkpoint to: {self.best_val_checkpoint_path}!')

            if self.grad_step % self.num_save_ckpt_steps == 0:
                save_path = self.best_val_checkpoint_path.replace('.pt', f'_{self.grad_step}.pt')
                torch.save({
                    'model_state_dict': self.save_trainable_weights(model),
                    'step': self.grad_step, 
                    self.metric_for_best_model: val_metric
                }, save_path)
                print(f'\n-> Saved best model checkpoint to: {save_path}!')
            
            if self.scheduler_step_after_epoch and self.scheduler is not None:
                self.scheduler.step(val_metric)
            return self.eval_metrics

    def compute_eval_metrics(self, 
                             model: nn.Module, step: int,
                             max_batches: int = None,
                             dataloader: DataLoader = None,
                             **kwargs: any) -> dict[any]:
        """
        One evaluation loop over a validation dataset
        """
        max_batches = (self.max_eval_batches if max_batches is None else max_batches)
        dataloader = self.eval_loader if dataloader is None else dataloader
        pbar = tqdm(dataloader, leave=False, colour='green',
                    desc=f'Evaluating at step {step}')
        
        model.eval()
        step_loss = 0
        step_eval_metrics = {}
        with torch.no_grad():
            for ix, data in enumerate(pbar):
                loss, eval_metrics = self.compute___loss(model, data)
                if not self.compute_loss_backprop:
                    loss = loss.item()  # otherwise already float
                if ix == 0:
                    step_eval_metrics[self.metric_for_best_model] = [loss]
                    for k, v in eval_metrics.items():
                        step_eval_metrics[f'eval/{k}'] = [v]
                else:
                    step_eval_metrics[self.metric_for_best_model].append(loss)
                    for k, v in eval_metrics.items():
                        step_eval_metrics[f'eval/{k}'].append(v)
                        
                step_loss += loss
                desc = f"Evaluating at step {step} | loss: {step_loss / (ix + 1):.3f}"
                if self.optimizer is not None:
                    desc += f" | lr: {self.optimizer.param_groups[0]['lr']:.5f}"
                pbar.set_description(desc)
                if ix == max_batches:
                    break

            # Average over batches
            for k, v in step_eval_metrics.items():
                step_eval_metrics[k] = sum(v) / len(v)
            print(f'Eval step {step}:', step_eval_metrics)
            del loss
            torch.cuda.empty_cache()
        return step_eval_metrics

    '''def compute_loss(self, model: nn.Module, data: torch.Tensor,
                     sample_idx: int = None, **kwargs: any,
                     ) -> tuple[torch.Tensor, dict[any]]:
        """
        Main method to determine how models are trained. 
        -> Defaults to next-token prediction / classification, 
           but override in child classes

        Args:
        - model: nn.Module, HF model to train
        - data: dict[torch.Tensor], HF datasets batch of data
        - sample_idx: int, index of batch in dataset
        """
        input_keys = {'input_ids', 'attention_mask'}
        inputs = {k: v 
                  for k, v in data.items() if k in input_keys}  

        outputs = model(**inputs, output_attentions=False, use_cache=False)
        
        outputs = outputs.get('logits')[..., :-1, :].contiguous()
        targets = data.get('labels')[..., 1:].contiguous()

        # Look at model outputs
        if self.print_samples and sample_idx is not None and (sample_idx + 1) % 100 == 0:
            decode_samples(outputs, targets, self.tokenizer, sample_idx)

        # Flatten and compute cross-entropy loss
        outputs = outputs.view(-1, outputs.shape[-1])
        targets = targets.view(-1).to(outputs.device)
        try:
            loss = self.criterion(outputs, targets)
        except Exception as e:
            print('outputs.shape', outputs.shape)
            print('targets.shape', targets.shape)
            raise e

        targets = targets.cpu()
        outputs = outputs.cpu()
        return loss, {'ppl': torch.exp(loss).item(), 'seq_len': targets.shape[-1] + 1}'''
    


    '''
    def compute_loss(self, model: nn.Module, data: torch.Tensor,
                 sample_idx: int = None, **kwargs: any,
                 ) -> tuple[torch.Tensor, dict[any]]:
    

        # 1) 找“输入应该先送到哪张卡”
        # 单卡时就是 cuda:0；device_map=auto 时通常是 embedding 所在设备
        try:
            input_device = model.get_input_embeddings().weight.device
        except Exception:
            input_device = next(model.parameters()).device

        # 2) 把可能需要的输入都一起带上
        input_keys = {'input_ids', 'attention_mask', 'position_ids'}

        inputs = {}
        for k, v in data.items():
            if k in input_keys:
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(input_device, non_blocking=True)
                else:
                    inputs[k] = v

        # 3) 前向

                # 是否允许更新 router
        update_router = self._should_update_router(model)

        # 1) router 选动作
        features = extract_router_features_from_batch(data).to(input_device)

        prefs = self._build_router_prefs(features.size(0), input_device)

        if update_router:
            router_logits = self.router(features, prefs)
            probs = torch.softmax(router_logits, dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()
            action_idx = int(action[0].item())
        else:
            with torch.no_grad():
                router_logits = self.router(features, prefs)
                probs = torch.softmax(router_logits, dim=-1)
                action = probs.argmax(dim=-1)   # eval 时直接 greedy 更稳
                action_idx = int(action[0].item())
            dist = None

        cfg = self.router_actions[action_idx]
        set_runtime_hybrid_cfg(model, {
            "window_size": cfg.window_size,
            "decode_window_size": cfg.window_size,
        })

        # 2) 主模型前向
        outputs = model(**inputs, output_attentions=False, use_cache=False)
        logits = outputs.get('logits')[..., :-1, :].contiguous()
        targets = data.get('labels')[..., 1:].contiguous().to(logits.device, non_blocking=True)

        logits = logits.view(-1, logits.shape[-1])
        targets = targets.view(-1)
        loss = self.criterion(logits, targets)

        # 3) 只在训练时更新 router
        if update_router:
            reward = (-loss.detach().float()).item() - self.lambda_cost * (cfg.window_size / 128.0)
            adv = reward - self.router_baseline
            self.router_baseline = 0.9 * self.router_baseline + 0.1 * reward

            # 这里直接用 sample 出来的 action tensor
            log_prob = dist.log_prob(action)
            router_loss = -(log_prob[0] * adv)

            self.router_optimizer.zero_grad()
            router_loss.backward()
            self.router_optimizer.step()
            
       
        

        
        # 5) 只为日志计算 ppl
        loss_for_log = loss.detach().float().cpu()
        ppl = torch.exp(loss_for_log).item()

        return loss, {'ppl': ppl, 'seq_len': targets.shape[-1] + 1}
    '''

    def compute___loss(
    self,
    model: nn.Module,
    data: torch.Tensor,
    sample_idx: int = None,
    **kwargs: any,
) -> tuple[torch.Tensor, dict[any]]:

        # 1) 找输入设备
        try:
            input_device = model.get_input_embeddings().weight.device
        except Exception:
            input_device = next(model.parameters()).device

        # 2) 搬输入
        input_keys = {'input_ids', 'attention_mask', 'position_ids'}
        inputs = {}
        for k, v in data.items():
            if k in input_keys:
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(input_device, non_blocking=True)
                else:
                    inputs[k] = v

        labels = data.get('labels')
        if isinstance(labels, torch.Tensor):
            labels = labels.to(input_device, non_blocking=True)

        # Seq2seq-style eval batches can arrive as:
        #   input_ids = prompt
        #   labels    = target
        # For causal-LM loss we need teacher-forcing inputs:
        #   input_ids = prompt + target
        #   labels    = [-100] * len(prompt) + target
        if (
            isinstance(labels, torch.Tensor)
            and "input_ids" in inputs
            and inputs["input_ids"].shape[-1] != labels.shape[-1]
        ):
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask")

            merged_input_ids = []
            merged_attention_mask = []
            merged_labels = []

            batch_size = input_ids.size(0)
            for b in range(batch_size):
                prompt_mask = (
                    attention_mask[b].bool()
                    if attention_mask is not None
                    else torch.ones_like(input_ids[b], dtype=torch.bool)
                )
                prompt_ids = input_ids[b][prompt_mask]
                target_ids = labels[b][labels[b] != -100]

                full_input_ids = torch.cat([prompt_ids, target_ids], dim=0)
                full_labels = torch.cat([
                    torch.full_like(prompt_ids, -100),
                    target_ids,
                ], dim=0)
                full_attention_mask = torch.ones_like(full_input_ids)

                merged_input_ids.append(full_input_ids)
                merged_labels.append(full_labels)
                merged_attention_mask.append(full_attention_mask)

            max_len = max(x.size(0) for x in merged_input_ids)
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(self.tokenizer, "eos_token_id", 0)

            padded_input_ids = input_ids.new_full((batch_size, max_len), pad_token_id)
            padded_attention_mask = input_ids.new_zeros((batch_size, max_len))
            padded_labels = labels.new_full((batch_size, max_len), -100)

            for b in range(batch_size):
                cur_len = merged_input_ids[b].size(0)
                padded_input_ids[b, :cur_len] = merged_input_ids[b]
                padded_attention_mask[b, :cur_len] = merged_attention_mask[b]
                padded_labels[b, :cur_len] = merged_labels[b]

            inputs["input_ids"] = padded_input_ids
            inputs["attention_mask"] = padded_attention_mask
            labels = padded_labels

        seq_len = labels.shape[-1]

        # 是否允许更新 router
        update_router = self._should_update_router(model)

        features = extract_router_features_from_batch(data).to(input_device)

        prefs = self._build_router_prefs(features.size(0), input_device)

        router_logits = self.router(features, prefs)              # [B, A]
        temperature = getattr(self, "router_temperature", 1.5)
        probs = torch.softmax(router_logits / temperature, dim=-1)  # [B, A]
        batch_probs = probs.mean(dim=0, keepdim=True)               # [1, A]

        action_idx, action, dist = self._select_router_action(batch_probs, update_router)

        cfg = self.router_actions[action_idx]








        # 3) router 选 batch-level action
        
        set_runtime_hybrid_cfg(model, {
            "window_size": cfg.window_size,
            "decode_window_size": cfg.window_size,
            "mix_alpha": getattr(cfg, "mix_alpha", 0.5),
            "mode": getattr(cfg, "mode", "balanced"),
            "preserve_softmax_layers": getattr(cfg, "preserve_softmax_layers", 0),
            "action_name": getattr(cfg, "name", f"action_{action_idx}"),
        })

        
        if input_device.type == "cuda":
            torch.cuda.synchronize(device=input_device)
        forward_start = time.perf_counter()
        model_forward_context = (
            torch.no_grad if (update_router and not model.training) else nullcontext
        )
        with model_forward_context():
            outputs = model(**inputs, output_attentions=False, use_cache=False)
        if input_device.type == "cuda":
            torch.cuda.synchronize(device=input_device)
        forward_ms = (time.perf_counter() - forward_start) * 1000.0
        raw_logits = outputs.get("logits")                         # [B, T, V]
        shift_logits = raw_logits[:, :-1, :].contiguous()         # [B, T-1, V]
        shift_labels = labels[:, 1:].contiguous()                 # [B, T-1]

        print("raw_logits.shape:", tuple(raw_logits.shape))
        print("shift_logits.shape:", tuple(shift_logits.shape))
        print("shift_labels.shape:", tuple(shift_labels.shape))

        logits = shift_logits.view(-1, shift_logits.size(-1))     # [(B*(T-1)), V]
        targets = shift_labels.view(-1)                           # [(B*(T-1))]

        print("final logits.shape:", tuple(logits.shape))
        print("final targets.shape:", tuple(targets.shape))

        loss = self.criterion(logits, targets)


        '''# 4) 主模型前向
        outputs = model(**inputs, output_attentions=False, use_cache=False)
        logits = outputs.get('logits')[..., :-1, :].contiguous()
        targets = labels[..., 1:].contiguous().to(logits.device, non_blocking=True)

        logits = logits.view(-1, logits.shape[-1])
        targets = targets.view(-1)


        print("=== debug compute___loss ===")
        print("logits.shape:", logits.shape)
        print("targets.shape:", targets.shape)
        print("logits.ndim:", logits.ndim)
        print("targets.ndim:", targets.ndim)

        

        if hasattr(logits, "dtype"):
            print("logits.dtype:", logits.dtype)
        if hasattr(targets, "dtype"):
            print("targets.dtype:", targets.dtype)


        loss = self.criterion(logits, targets)'''

        #raw_logits = outputs.get("logits")
        print("raw_logits.requires_grad =", raw_logits.requires_grad)
        print("raw_logits.grad_fn =", raw_logits.grad_fn)

        num_trainable = sum(p.requires_grad for p in model.parameters())
        print("num_trainable_params =", num_trainable)

        found = False
        for name, p in model.named_parameters():
            if p.requires_grad:
                print("example trainable param:", name, tuple(p.shape))
                found = True
                break
        if not found:
            print("NO trainable params found in model")

        # 5) router policy gradient 更新
        router_loss_value = 0.0
        reward = 0.0
        if update_router:
            action_cost = compute_action_cost_penalty(
                action_name=getattr(cfg, "name", f"action_{action_idx}"),
                window_size=cfg.window_size,
                mix_alpha=getattr(cfg, "mix_alpha", 0.5),
                preserve_softmax_layers=getattr(cfg, "preserve_softmax_layers", 0),
                mode=getattr(cfg, "mode", "balanced"),
                device=input_device,
            )

            reward = compute_runtime_reward(
                lm_loss_value=float(loss.detach().cpu()),
                forward_ms=float(forward_ms),
                action_cost_value=float(action_cost.detach().cpu()),
                quality_weight=self.router_quality_weight,
                latency_weight=self.router_latency_weight,
                cost_weight=self.router_cost_weight,
            ) - self.lambda_cost * float(action_cost.detach().cpu())
            adv = reward - self.router_baseline
            self.router_baseline = 0.95 * self.router_baseline + 0.05 * reward

            log_prob = dist.log_prob(action)   # [1]
            entropy = -(batch_probs * batch_probs.clamp_min(1e-8).log()).sum(dim=-1).mean()

            router_loss = -(log_prob * adv).mean() - self.router_entropy_coef * entropy

            self.router_optimizer.zero_grad()
            router_loss.backward()
            self.router_optimizer.step()

            router_loss_value = float(router_loss.detach().cpu())
            self.router_updates_applied += 1

        self.router_online_steps += 1
        self._maybe_log_router_step(
            action_idx=action_idx,
            cfg=cfg,
            features=features,
            prefs=prefs,
            batch_probs=batch_probs,
            loss=loss,
            forward_ms=forward_ms,
            reward=reward,
            router_loss_value=router_loss_value,
            updated=update_router,
        )

        # 6) 日志
        loss_for_log = loss.detach().float().cpu()
        ppl = torch.exp(loss_for_log).item()
        '''
        info = {
            'ppl': ppl,
            'seq_len': seq_len,
            'router_action_idx': action_idx,
            'router_action_name': getattr(cfg, "name", f"action_{action_idx}"),
            'router_window_size': cfg.window_size,
            'router_mix_alpha': getattr(cfg, "mix_alpha", 0.5),
            'router_mode': getattr(cfg, "mode", "balanced"),
            'router_reward': reward,
            'router_baseline': float(self.router_baseline),
            'router_loss': router_loss_value,
        }
        '''
        info = {
    'ppl': float(ppl),
    'seq_len': float(seq_len),
    'forward_ms': float(forward_ms),
    'router_action_idx': float(action_idx),
    'router_window_size': float(cfg.window_size),
    'router_mix_alpha': float(getattr(cfg, "mix_alpha", 0.5)),
    'router_preserve_softmax_layers': float(getattr(cfg, "preserve_softmax_layers", 0)),
    'router_updated': float(1.0 if update_router else 0.0),
    'router_reward': float(reward),
    'router_baseline': float(self.router_baseline),
    'router_loss': float(router_loss_value),
}
        return loss, info

    def save_trainable_weights(self, model: nn.Module):
        """
        Save checkpoint with only weights actively being trained (e.g., for adapters). 
        Make sure to later load with model.load_state_dict(state_dict, strict=False)
        """
        with torch.no_grad():
            state_dict = OrderedDict()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    state_dict[n] = p.cpu()  # assurance
            return state_dict
        
    def init_checkpointing(self,
                           args: ArgumentParser,
                           checkpoint_suffix: str) -> None:
        """
        Initialize checkpointing attributes

        Inputs:
        - args: Argparse or HuggingFace TrainingArguments object
        - checkpoint_suffix: str to append to checkpoint name
        """
        self.best_val_checkpoint_path = f'{join(args.checkpoint_dir, args.run_name)}.pt'
        if checkpoint_suffix is not None:
            self.best_val_checkpoint_path = self.best_val_checkpoint_path.replace(
                '.pt', f'{checkpoint_suffix}.pt')
        print(f'-> Saving best model checkpoint to {self.best_val_checkpoint_path}')
        if self.save_results:
            self.results_path = self.best_val_checkpoint_path.replace(
                '.pt', '.csv').replace(args.checkpoint_dir, args.results_dir)
            print(f'-> Saving results to {self.results_path}')
        if self.router_save_path is None:
            self.router_save_path = self.best_val_checkpoint_path.replace('.pt', '_router.pt')
            print(f'-> Saving router checkpoint to {self.router_save_path}')
        if self.router_replay_path is None and self.results_path is not None:
            self.router_replay_path = self.results_path.replace('.csv', '_router_replay.json')
            self.router_logger = ReplayLogger(self.router_replay_path)
            print(f'-> Saving router replay log to {self.router_replay_path}')

        # Best metric setup
        self.best_val_metric = 0 if self.greater_is_better else 1e10
        self.best_val_metric_epoch = 0
        self.best_val_metric_step = 0
        self.best_train_metric = 0 if self.greater_is_better else 1e10
        self.best_train_metric_epoch = 0
        self.best_train_metric_step = 0
        self.metric_for_best_model = self.metric_for_best_model
        if self.metric_for_best_model is not None:
            if 'eval' not in self.metric_for_best_model:
                self.metric_for_best_model = f'eval/{self.metric_for_best_model}'
    '''
    def sweep_router_actions(self, model, max_batches: int = 20):
        """
        固定每个 action，在同一小段 eval 数据上跑一遍，
        比较 ppl / latency / loss。
        """
        results = []

        old_forced = getattr(self, "forced_action_idx", None)

        for action_idx, action_cfg in enumerate(self.router_actions):
            self.forced_action_idx = action_idx

            ppl_list = []
            latency_list = []
            loss_list = []

            for i, batch in enumerate(self.eval_loader):
                if i >= max_batches:
                    break

                with torch.no_grad():
                    loss, info = self.compute_loss()

                loss_list.append(float(loss.detach().cpu()))
                ppl_list.append(float(info["ppl"]))
                latency_list.append(float(info["forward_ms"]))

            result = {
                "action_idx": action_idx,
                "name": getattr(action_cfg, "name", f"action_{action_idx}"),
                "window_size": int(action_cfg.window_size),
                "mix_alpha": float(getattr(action_cfg, "mix_alpha", 0.5)),
                "preserve_softmax_layers": int(getattr(action_cfg, "preserve_softmax_layers", 0)),
                "avg_loss": sum(loss_list) / len(loss_list),
                "avg_ppl": sum(ppl_list) / len(ppl_list),
                "avg_forward_ms": sum(latency_list) / len(latency_list),
            }
            print(result)
            results.append(result)

        self.forced_action_idx = old_forced
        return results
        '''
    def sweep_router_actions(self, model, max_batches: int = 20):
        """
        固定每个 action，在同一小段 eval 数据上跑一遍，
        比较 ppl / latency / loss。
        """
        results = []

        old_forced = getattr(self, "forced_action_idx", None)
        old_training = model.training

        model.eval()

        try:
            for action_idx, action_cfg in enumerate(self.router_actions):
                self.forced_action_idx = action_idx

                ppl_list = []
                latency_list = []
                loss_list = []

                for i, batch in enumerate(self.eval_loader):
                    if i >= max_batches:
                        break

                    global_step = action_idx * max_batches + i

                    with torch.no_grad():
                        loss, info = self.compute___loss(model, batch, global_step)

                    loss_list.append(float(loss.detach().cpu()))
                    ppl_list.append(float(info["ppl"]))
                    latency_list.append(float(info["forward_ms"]))

                if len(loss_list) == 0:
                    result = {
                        "action_idx": action_idx,
                        "name": getattr(action_cfg, "name", f"action_{action_idx}"),
                        "window_size": int(action_cfg.window_size),
                        "mix_alpha": float(getattr(action_cfg, "mix_alpha", 0.5)),
                        "preserve_softmax_layers": int(getattr(action_cfg, "preserve_softmax_layers", 0)),
                        "avg_loss": float("nan"),
                        "avg_ppl": float("nan"),
                        "avg_forward_ms": float("nan"),
                    }
                else:
                    result = {
                        "action_idx": action_idx,
                        "name": getattr(action_cfg, "name", f"action_{action_idx}"),
                        "window_size": int(action_cfg.window_size),
                        "mix_alpha": float(getattr(action_cfg, "mix_alpha", 0.5)),
                        "preserve_softmax_layers": int(getattr(action_cfg, "preserve_softmax_layers", 0)),
                        "avg_loss": sum(loss_list) / len(loss_list),
                        "avg_ppl": sum(ppl_list) / len(ppl_list),
                        "avg_forward_ms": sum(latency_list) / len(latency_list),
                    }

                print(result)
                results.append(result)

        finally:
            self.forced_action_idx = old_forced
            if old_training:
                model.train()

        print(f"-> Router sweep results_path: {self.results_path}")
        print(f"-> Router sweep num_results: {len(results)}")
        if self.results_path is not None and len(results) > 0:
            sweep_path = self.results_path.replace(".csv", "_router_sweep.csv")
            sweep_dir = os.path.dirname(sweep_path)
            if sweep_dir != "":
                os.makedirs(sweep_dir, exist_ok=True)
            pd.DataFrame(results).to_csv(sweep_path, index=False)
            print(f"-> Saving router sweep results to {sweep_path}")
        elif self.results_path is None:
            print("-> Skipping router sweep save: trainer.results_path is None")
        else:
            print("-> Skipping router sweep save: results is empty")

        return results
