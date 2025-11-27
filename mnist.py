# %%
from collections.abc import Callable
from mnist_dataloader import MnistDataloader
import matplotlib.pyplot as plt
import torch as tch
import torch.nn.functional as F
import numpy as np
from array import array  # type: ignore
import seaborn as sns

sns.set_theme()

DEVICE = "cuda" if tch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

TRAIN_XS, TRAIN_YS = (
    "train-images-idx3-ubyte/train-images-idx3-ubyte",
    "train-labels-idx1-ubyte/train-labels-idx1-ubyte",
)
TEST_XS, TEST_YS = (
    "t10k-images-idx3-ubyte/t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte",
)

MLP_EMBED_DIM = 640
CONV_EMBED_DIM = 32
IMG_SIDE_LEN = 28
CLASSES = 10

EPOCHS = 20


# %%
def show_images(images: list[np.ndarray], title_texts: list[str]) -> None:
    cols = 5
    rows = int(len(images) / cols) + 1
    plt.figure(figsize=(30, 20))  # type: ignore
    index = 1
    for x in zip(images, title_texts):
        image = x[0]
        title_text = x[1]
        plt.subplot(rows, cols, index)  # type: ignore
        plt.imshow(image, cmap=plt.cm.gray)  # type: ignore
        if title_text != "":
            plt.title(title_text, fontsize=15)  # type: ignore
        index += 1
    plt.show()  # type: ignore


# %%

x_train, y_train, x_test, y_test = MnistDataloader(
    TRAIN_XS, TRAIN_YS, TEST_XS, TEST_YS
).load_data()

# %%
# show_images(x_test[:10], [str(label) for label in y_test[:10]])

# %%
# get a bit of info about the structure of the data:
print(f"{type(x_train[0]) = }")
print(f"{type(y_train[0]) = }")
print(f"{x_train[0].shape = }")


# %%
# create a dataset class
class Dataset(tch.utils.data.Dataset[tuple[tch.Tensor, tch.Tensor]]):
    def __init__(self, img: tch.Tensor, label: tch.Tensor):
        self.x = img
        self.y = label

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]

    def __len__(self):
        return len(self.x)


# create dataloaders
train_dataset = Dataset(x_train, y_train)  # type: ignore
test_dataset = Dataset(x_test, y_test)  # type: ignore
train_loader = tch.utils.data.DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = tch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=True)


# %%


class SimpleNet(tch.nn.Module):
    def __init__(self):
        super().__init__()  # type: ignore
        self.relu = tch.nn.ReLU()
        self.dropout = tch.nn.Dropout(p=0.01)
        self.embed = tch.nn.Linear(IMG_SIDE_LEN**2, MLP_EMBED_DIM)
        self.l1 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.l2 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.l3 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.l4 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.l5 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.l6 = tch.nn.Linear(MLP_EMBED_DIM, MLP_EMBED_DIM)
        self.unembed = tch.nn.Linear(MLP_EMBED_DIM, CLASSES)

    def forward(self, x: tch.Tensor) -> tch.Tensor:
        x = x.reshape(-1, IMG_SIDE_LEN**2)

        x = self.dropout(self.relu(self.embed(x)))

        x = self.dropout(self.relu(self.l1(x)))
        x = self.dropout(self.relu(self.l2(x)))
        x = self.dropout(self.relu(self.l3(x)))
        x = self.dropout(self.relu(self.l4(x)))
        x = self.dropout(self.relu(self.l5(x)))
        x = self.dropout(self.relu(self.l6(x)))

        # softmax is done in the loss.
        return self.unembed(x)


class ConvNet(tch.nn.Module):
    def __init__(self):
        super().__init__()  # type: ignore

        D = CONV_EMBED_DIM
        SIDE = IMG_SIDE_LEN

        self.relu = tch.nn.ReLU()
        self.embed = tch.nn.Conv2d(1, D, kernel_size=1, stride=1, padding=0)

        self.embed_ln = tch.nn.LayerNorm([D, SIDE, SIDE])

        self.conv1 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)
        self.conv2 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)
        self.conv3 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)
        self.conv4 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)
        self.conv5 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)
        self.conv6 = tch.nn.Conv2d(D, D, kernel_size=3, stride=1, padding=1)

        self.ln1 = tch.nn.LayerNorm([D, SIDE, SIDE])
        self.ln2 = tch.nn.LayerNorm([D, SIDE, SIDE])
        self.ln3 = tch.nn.LayerNorm([D, SIDE, SIDE])
        self.ln4 = tch.nn.LayerNorm([D, SIDE, SIDE])
        self.ln5 = tch.nn.LayerNorm([D, SIDE, SIDE])
        self.ln6 = tch.nn.LayerNorm([D, SIDE, SIDE])

        self.gap = tch.nn.AdaptiveAvgPool2d((1, 1))

        self.unembed = tch.nn.Linear(D, CLASSES)

    def forward(self, x: tch.Tensor) -> tch.Tensor:
        SIDE = IMG_SIDE_LEN

        x = x.reshape(-1, 1, SIDE, SIDE)

        x = self.embed_ln(self.embed(x))

        x = x + self.relu(self.ln1(self.conv1(x)))
        x = x + self.relu(self.ln2(self.conv2(x)))
        x = x + self.relu(self.ln3(self.conv3(x)))
        x = x + self.relu(self.ln4(self.conv4(x)))
        x = x + self.relu(self.ln5(self.conv5(x)))
        x = x + self.relu(self.ln6(self.conv6(x)))

        x = self.gap(x)

        x = x.view(-1, CONV_EMBED_DIM)

        # softmax is done in the loss.
        return self.unembed(x)


class ResidualBlock(tch.nn.Module):
    def __init__(self, filters: int, image_size: int):
        super().__init__()  # type: ignore

        self.filters = filters
        self.se_channels = max(filters // 8, 4)
        self.image_size = image_size

        # self.relu = tch.nn.ReLU()
        # replace with squared clipped ReLU (f(x) = clip(x, 0, 1) ** 2)
        self.relu: Callable[[tch.Tensor], tch.Tensor] = (
            lambda x: tch.clamp(x, 0.0, 2.0) ** 2
        )
        self.sigmoid = tch.nn.Sigmoid()
        # Two 3x3 convolutions.
        self.conv1 = tch.nn.Conv2d(filters, filters, 3, padding=1)
        self.conv2 = tch.nn.Conv2d(filters, filters, 3, padding=1)
        # SE layer, i.e.:
        # - Global average pooling layer (FILTERS×7×7 to FILTERS)
        # - Fully connected layer (FILTERS to SE_CHANNELS)
        # - ReLU
        # - Fully connected layer (SE_CHANNELS to 2×FILTERS).
        # - 2×FILTERS is split into two FILTERS sized vectors W and B
        # - Z = Sigmoid(W)
        # - Output of the SE layer is (Z × input) + B.
        self.global_avg_pool = tch.nn.AdaptiveAvgPool2d(1)
        self.fc1 = tch.nn.Linear(filters, self.se_channels)
        self.fc2 = tch.nn.Linear(self.se_channels, 2 * filters)
        # layer norms for the two convolutions
        self.conv1_ln = tch.nn.LayerNorm([filters, image_size, image_size])
        self.conv2_ln = tch.nn.LayerNorm([filters, image_size, image_size])

    def forward(self, inp: tch.Tensor) -> tch.Tensor:
        # perform two convolutions
        x = self.relu(self.conv1_ln(self.conv1(inp)))
        x = self.relu(self.conv2_ln(self.conv2(x)))
        # SE layer
        se = self.global_avg_pool(x).view(-1, self.filters)
        se = self.fc1(se)
        se = self.relu(se)
        se = self.fc2(se)
        w = se[:, : self.filters].view(-1, self.filters, 1, 1)
        b = se[:, self.filters :].view(-1, self.filters, 1, 1)
        z = self.sigmoid(w)
        # excitation:
        x = (z * x) + b
        # add residual
        return x + inp


class ResSENet(tch.nn.Module):
    def __init__(self):
        super().__init__()  # type: ignore

        D = CONV_EMBED_DIM
        SIDE = IMG_SIDE_LEN

        self.embed = tch.nn.Conv2d(1, D, kernel_size=1, stride=1, padding=0)

        self.embed_ln = tch.nn.LayerNorm([D, SIDE, SIDE])

        self.resblock1 = ResidualBlock(D, SIDE)
        self.resblock2 = ResidualBlock(D, SIDE)
        self.resblock3 = ResidualBlock(D, SIDE)
        self.resblock4 = ResidualBlock(D, SIDE)
        self.resblock5 = ResidualBlock(D, SIDE)
        self.resblock6 = ResidualBlock(D, SIDE)
        self.resblock7 = ResidualBlock(D, SIDE)
        self.resblock8 = ResidualBlock(D, SIDE)
        self.resblock9 = ResidualBlock(D, SIDE)

        self.gap = tch.nn.AdaptiveAvgPool2d((1, 1))

        self.unembed = tch.nn.Linear(D, CLASSES)

    def forward(self, x: tch.Tensor) -> tch.Tensor:
        SIDE = IMG_SIDE_LEN

        x = x.reshape(-1, 1, SIDE, SIDE)

        x = self.embed_ln(self.embed(x))

        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)
        x = self.resblock5(x)
        x = self.resblock6(x)
        x = self.resblock7(x)
        x = self.resblock8(x)
        x = self.resblock9(x)

        x = self.gap(x)

        x = x.view(-1, CONV_EMBED_DIM)

        # softmax is done in the loss.
        return self.unembed(x)


# %%
# create the model and optimizer
model = ResSENet()
optimizer = tch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)


# create a loss function to match the probability distribution
def loss_fn(prediction_logits: tch.Tensor, target_labels: tch.Tensor) -> tch.Tensor:
    return F.cross_entropy(prediction_logits, target_labels)


# %%
def augment(images: tch.Tensor) -> tch.Tensor:
    # generate batch_size random floats:
    batch_size = images.shape[0]
    h_random_floats = tch.rand(batch_size)
    v_random_floats = tch.rand(batch_size)
    hl_mask = h_random_floats < 0.125
    hr_mask = (h_random_floats >= 0.125) & (h_random_floats < 0.25)
    vl_mask = v_random_floats < 0.125
    vr_mask = (v_random_floats >= 0.125) & (v_random_floats < 0.25)

    # roll the images accordingly
    images[hl_mask] = tch.roll(images[hl_mask], shifts=-2, dims=2)
    images[hr_mask] = tch.roll(images[hr_mask], shifts=2, dims=2)
    images[vl_mask] = tch.roll(images[vl_mask], shifts=-2, dims=1)
    images[vr_mask] = tch.roll(images[vr_mask], shifts=2, dims=1)

    return images


# %%
def train(
    model: tch.nn.Module,
    optimizer: tch.optim.Optimizer,
    train_loader: tch.utils.data.DataLoader[tuple[tch.Tensor, tch.Tensor]],
    val_loader: tch.utils.data.DataLoader[tuple[tch.Tensor, tch.Tensor]],
    epochs: int,
    device: str,
) -> tuple[
    list[tuple[int, float]],
    list[tuple[int, float]],
    list[tuple[int, float]],
    list[tuple[int, float]],
]:
    losses: list[tuple[int, float]] = []
    test_losses: list[tuple[int, float]] = []
    accuracies: list[tuple[int, float]] = []
    test_accuracies: list[tuple[int, float]] = []
    dl_len = len(train_loader)
    print(f"START: {dl_len} datapoints")
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}")
        model.train()
        for batch_idx, (image, digit_index) in enumerate(train_loader):
            image = image.to(tch.float32)
            digit = F.one_hot(digit_index, CLASSES).to(tch.float32)
            image = augment(image)
            # move the data to the device
            image = image.to(device)
            digit = digit.to(device)
            optimizer.zero_grad()
            prediction = model(image)
            loss = loss_fn(prediction, digit)
            loss.backward()  # type: ignore
            # tch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            loss_value = loss.item()
            total_batch_idx = epoch * dl_len + batch_idx
            losses.append((total_batch_idx, loss_value))

            # compute accuracy
            with tch.no_grad():
                predicted_classes = tch.argmax(prediction, dim=1)
                true_classes = digit_index.to(device)
                correct = (predicted_classes == true_classes).sum().item()
                accuracy = correct / image.size(0)
                accuracies.append((total_batch_idx, accuracy))

            print(
                f"batch {batch_idx}/{dl_len}: loss {loss_value:.7f} accuracy {accuracy * 100.0:.2f}%",
                end="\r",
            )
            if batch_idx == dl_len - 1 or batch_idx % 10 == 0:
                if batch_idx == dl_len - 1:
                    print("")  # newline for readability
                test_loss = 0.0
                test_accuracy = 0.0
                model.eval()
                with tch.no_grad():
                    for i, (image, index) in enumerate(val_loader):
                        # if not at last batch, take only small subset for speed
                        if batch_idx != dl_len - 1:
                            if i > 0:
                                break

                        image = image.to(tch.float32).to(device)
                        digit = F.one_hot(index, CLASSES).to(tch.float32).to(device)

                        prediction = model(image)
                        loss = loss_fn(prediction, digit)
                        test_loss += loss.item()

                        # compute accuracy
                        predicted_classes = tch.argmax(prediction, dim=1)
                        true_classes = index.to(device)
                        correct = (predicted_classes == true_classes).sum().item()
                        accuracy = correct / image.size(0)
                        test_accuracy += accuracy

                N = len(val_loader) if batch_idx == dl_len - 1 else 1

                test_loss /= N
                test_losses.append((total_batch_idx, test_loss))
                test_accuracy /= N
                test_accuracies.append((total_batch_idx, test_accuracy))
                if batch_idx == dl_len - 1:
                    print(f"test accuracy {test_accuracy * 100.0:.2f}%")
                model.train()

        # linear learning rate decay to 0
        optimizer.param_groups[0]["lr"] = 1e-3 * (1 - (epoch + 1) / epochs)
    return losses, test_losses, accuracies, test_accuracies


# %%
print(f"Training on device {tch.cuda.get_device_name(0)}")
model = model.to(DEVICE)
loss_trace, val_loss_trace, accuracies, test_accuracies = train(
    model, optimizer, train_loader, test_loader, epochs=EPOCHS, device=DEVICE
)


# %%
# plot the loss trace and accuracy traces together
def plot_traces(
    loss_trace: list[tuple[int, float]],
    val_loss_trace: list[tuple[int, float]],
    accuracies: list[tuple[int, float]],
    test_accuracies: list[tuple[int, float]],
):
    def smooth(
        indices: list[int], values: list[float], window_size: int = 11
    ) -> list[tuple[int, float]]:
        # (df["total_batch"][500:][HALF:-HALF] / 6104,)
        # (np.convolve(df["loss"][500:], np.ones(CONV) / CONV, "valid"),)
        half = (window_size - 1) // 2
        smoothed_indices = indices[half:-half]
        smoothed_values = np.convolve(
            values, np.ones(window_size) / window_size, "valid"
        )
        return list(zip(smoothed_indices, smoothed_values))

    fig, ax1 = plt.subplots()  # type: ignore

    loss_trace = smooth(
        [x[0] for x in loss_trace], [x[1] for x in loss_trace], window_size=51
    )
    val_loss_trace = smooth(
        [x[0] for x in val_loss_trace], [x[1] for x in val_loss_trace], window_size=11
    )
    accuracies = smooth(
        [x[0] for x in accuracies], [x[1] for x in accuracies], window_size=51
    )
    test_accuracies = smooth(
        [x[0] for x in test_accuracies], [x[1] for x in test_accuracies], window_size=11
    )

    ax1.set_xlabel("Batch Index")  # type: ignore
    ax1.set_ylabel("Loss")  # type: ignore
    ax1.plot(  # type: ignore
        [x[0] for x in loss_trace],
        [x[1] for x in loss_trace],
        label="Training Loss",
        color="tab:blue",
    )
    ax1.plot(  # type: ignore
        [x[0] for x in val_loss_trace],
        [x[1] for x in val_loss_trace],
        label="Validation Loss",
        color="tab:orange",
    )
    ax1.tick_params(axis="y")  # type: ignore

    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

    ax2.set_ylabel("Accuracy")  # we already handled the x-label with ax1 # type: ignore
    ax2.plot(  # type: ignore
        [x[0] for x in accuracies],
        [x[1] for x in accuracies],
        label="Training Accuracy",
        color="tab:green",
    )
    ax2.plot(  # type: ignore
        [x[0] for x in test_accuracies],
        [x[1] for x in test_accuracies],
        label="Validation Accuracy",
        color="tab:red",
    )
    ax2.tick_params(axis="y")  # type: ignore

    fig.tight_layout()  # otherwise the right y-label is slightly clipped
    fig.legend(loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)  # type: ignore
    plt.show()  # type: ignore
    # save
    fig.savefig("training_validation_traces.png")  # type: ignore


plot_traces(loss_trace, val_loss_trace, accuracies, test_accuracies)

# %%

# record final test accuracy
model.eval()
correct = 0
total = 0
with tch.no_grad():
    for images, labels in test_loader:
        images = images.to(tch.float32).to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(images)
        predicted = tch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"Final Test Accuracy: {100 * correct / total:.2f}%")
