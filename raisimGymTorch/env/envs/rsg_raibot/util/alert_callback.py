import wandb


def alert_callback(writer_type, update, avg_rwd):
    if writer_type != 'wandb':
        return 0

    if update % 500 == 0:
        wandb.alert(title="Training Update",
                    text=f"Update: {update}, Average Reward: {avg_rwd}",
                    level=wandb.AlertLevel.WARN if update % 5000 == 0 else wandb.AlertLevel.INFO,
                    wait_duration=600)
