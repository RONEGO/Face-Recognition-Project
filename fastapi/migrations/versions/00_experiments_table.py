import sqlalchemy as sa
from alembic import op

revision = "0.01"
down_revision = None

RESULTS = [
    ("HOG + PCA + логистическая регрессия", "none", 0.5311, 0.5480, 0.9387),
    ("HOG + PCA + логистическая регрессия", "flip+brightness", 0.4994, 0.5140, 0.9433),
    ("HOG + PCA + SVM", "none", 0.5261, 0.5400, 0.9346),
    ("HOG + PCA + SVM", "flip+brightness", 0.5004, 0.5020, 0.9402),
    ("SimpleCNN", "none", 0.4363, 0.4440, 0.9471),
    ("SimpleCNN", "flip+brightness", 0.4291, 0.4340, 0.9489),
    ("SmallResNet", "none", 0.4328, 0.4480, 0.9397),
    ("SmallResNet", "flip+brightness", 0.4207, 0.4380, 0.9509),
    ("FaceNet + классификатор", "none", 0.9676, 0.9680, 0.9997),
    ("FaceNet + классификатор", "flip+brightness", 0.9697, 0.9700, 0.9997),
    ("IResNet-50 + классификатор", "none", 0.7836, 0.7900, 0.9908),
    ("IResNet-50 + классификатор", "flip+brightness", 0.7913, 0.7980, 0.9913),
]


def upgrade() -> None:
    experiments = op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("augmentation", sa.String(), nullable=False),
        sa.Column("macro_f1", sa.Float(), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=False),
        sa.Column("roc_auc", sa.Float(), nullable=False),
    )

    rows = []
    for model, augmentation, f1, accuracy, auc in RESULTS:
        rows.append({
            "model": model,
            "augmentation": augmentation,
            "macro_f1": f1,
            "accuracy": accuracy,
            "roc_auc": auc,
        })
    op.bulk_insert(experiments, rows)


def downgrade() -> None:
    op.drop_table("experiments")
