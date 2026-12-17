"""WoundPulse-Net V2 model definitions extracted from the provided notebook."""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121

# PHASE 2: Diagnostic Pulse Generator

class DiagnosticPulseGenerator(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Small convolutional stem
        self.conv1 = layers.Conv2D(
            256,
            kernel_size=3,
            padding="same",
            activation="relu"
        )

        self.bn1 = layers.BatchNormalization()

        # Generates one evidence value per spatial location
        self.pulse_conv = layers.Conv2D(
            1,
            kernel_size=1,
            padding="same",
            activation="sigmoid"
        )

    def call(self, x, training=None):

        features = self.conv1(x)

        features = self.bn1(
            features,
            training=training
        )

        evidence = self.pulse_conv(features)

        return evidence

# PULSE-GUIDED FEATURE LAYER

class PulseGuidedFeatures(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.pulse_generator = DiagnosticPulseGenerator()

    def call(self, x, training=None):

        # Generate diagnostic evidence
        pulse = self.pulse_generator(
            x,
            training=training
        )

        # Use evidence to selectively activate features
        guided_features = x * pulse

        return guided_features, pulse

# PHASE 3: PULSE PROPAGATION CELL
# Initial version: Expand + Contract

class PulsePropagationCell(layers.Layer):

    def __init__(self, channels=1024, **kwargs):
        super().__init__(**kwargs)

        self.channels = channels

        # Feature transformation
        self.feature_conv = layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            activation="relu"
        )

        # Expand action
        self.expand_conv = layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            activation="relu"
        )

        # Contract action
        self.contract_conv = layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same",
            activation="relu"
        )

        # Learns how strongly to use each action
        self.action_selector = layers.Conv2D(
            2,
            kernel_size=1,
            padding="same",
            activation="softmax"
        )

        self.bn = layers.BatchNormalization()

    def call(self, features, pulse, training=None):

        # Base feature transformation
        transformed = self.feature_conv(features)

        # EXPAND
        expanded = self.expand_conv(transformed)

        # CONTRACT
        contracted = self.contract_conv(transformed)

        # ACTION SELECTION
        actions = self.action_selector(
            tf.concat(
                [pulse, tf.reduce_mean(transformed, axis=-1, keepdims=True)],
                axis=-1
            )
        )

        expand_weight = actions[:, :, :, 0:1]
        contract_weight = actions[:, :, :, 1:2]

        # COMBINE ACTIONS

        propagated = (
            expand_weight * expanded +
            contract_weight * contracted
        )

        propagated = self.bn(
            propagated,
            training=training
        )

        propagated = tf.nn.relu(propagated)

        return propagated, actions

# PHASE 4: MULTI-STEP PROPAGATION

class MultiStepPropagation(layers.Layer):

    def __init__(self, channels=1024, steps=3, **kwargs):
        super().__init__(**kwargs)

        self.steps = steps

        self.cells = [
            PulsePropagationCell(
                channels=channels
            )
            for _ in range(steps)
        ]

    def call(self, features, pulse, training=None):

        current_features = features

        all_actions = []

        for cell in self.cells:

            current_features, actions = cell(
                current_features,
                pulse,
                training=training
            )

            all_actions.append(actions)

        return current_features, all_actions

# PHASE 5: NON-LOCAL JUMP MECHANISM

class NonLocalJump(layers.Layer):

    def __init__(self, channels=1024, reduction=4, **kwargs):
        super().__init__(**kwargs)

        self.channels = channels
        self.reduced_channels = max(channels // reduction, 32)

        # Learn query representation
        self.query_conv = layers.Conv2D(
            self.reduced_channels,
            kernel_size=1,
            padding="same"
        )

        # Learn key representation
        self.key_conv = layers.Conv2D(
            self.reduced_channels,
            kernel_size=1,
            padding="same"
        )

        # Learn value representation
        self.value_conv = layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same"
        )

        self.output_conv = layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same"
        )

        self.bn = layers.BatchNormalization()

    def call(self, x, training=None):

        batch_size = tf.shape(x)[0]

        height = tf.shape(x)[1]
        width = tf.shape(x)[2]


        # QUERY


        query = self.query_conv(x)

        query = tf.reshape(
            query,
            [batch_size, height * width, self.reduced_channels]
        )


        # KEY


        key = self.key_conv(x)

        key = tf.reshape(
            key,
            [batch_size, height * width, self.reduced_channels]
        )


        # VALUE


        value = self.value_conv(x)

        value = tf.reshape(
            value,
            [batch_size, height * width, self.channels]
        )


        # SPATIAL SIMILARITY


        similarity = tf.matmul(
            query,
            key,
            transpose_b=True
        )

        similarity = similarity / tf.sqrt(
            tf.cast(
                self.reduced_channels,
                tf.float32
            )
        )

        attention = tf.nn.softmax(
            similarity,
            axis=-1
        )


        # NON-LOCAL INFORMATION TRANSFER


        jumped = tf.matmul(
            attention,
            value
        )

        jumped = tf.reshape(
            jumped,
            [batch_size, height, width, self.channels]
        )

        jumped = self.output_conv(jumped)

        jumped = self.bn(
            jumped,
            training=training
        )

        # Residual connection
        output = tf.nn.relu(
            x + jumped
        )

        return output, attention

# PHASE 5.1: FULL PULSE PROPAGATION CELL
# Expand + Contract + Jump

class FullPulsePropagationCell(layers.Layer):

    def __init__(self, channels=1024, **kwargs):
        super().__init__(**kwargs)

        self.channels = channels


        # BASE FEATURE TRANSFORMATION


        self.feature_conv = layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            activation="relu"
        )


        # EXPAND


        self.expand_conv = layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            activation="relu"
        )


        # CONTRACT


        self.contract_conv = layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same",
            activation="relu"
        )


        # JUMP


        self.jump_layer = NonLocalJump(
            channels=channels
        )


        # ACTION SELECTOR
        # 3 actions:
        # 0 = Expand
        # 1 = Contract
        # 2 = Jump


        self.action_selector = layers.Conv2D(
            3,
            kernel_size=1,
            padding="same",
            activation="softmax"
        )

        self.bn = layers.BatchNormalization()

    def call(self, features, pulse, training=None):

        transformed = self.feature_conv(features)

        # Expand
        expanded = self.expand_conv(
            transformed
        )

        # Contract
        contracted = self.contract_conv(
            transformed
        )

        # Jump
        jumped, jump_attention = self.jump_layer(
            transformed,
            training=training
        )


        # ACTION WEIGHTS


        action_input = tf.concat(
            [
                pulse,
                tf.reduce_mean(
                    transformed,
                    axis=-1,
                    keepdims=True
                )
            ],
            axis=-1
        )

        actions = self.action_selector(
            action_input
        )

        expand_weight = actions[:, :, :, 0:1]

        contract_weight = actions[:, :, :, 1:2]

        jump_weight = actions[:, :, :, 2:3]


        # PROPAGATION


        propagated = (
            expand_weight * expanded
            +
            contract_weight * contracted
            +
            jump_weight * jumped
        )

        propagated = self.bn(
            propagated,
            training=training
        )

        propagated = tf.nn.relu(
            propagated
        )

        return propagated, actions, jump_attention

# PHASE 6: ADAPTIVE STOPPING CONTROLLER

class AdaptiveStopController(layers.Layer):

    def __init__(self, channels=1024, **kwargs):
        super().__init__(**kwargs)

        self.conv1 = layers.Conv2D(
            128,
            kernel_size=1,
            padding="same",
            activation="relu"
        )

        # Produces spatial stopping evidence
        self.stop_conv = layers.Conv2D(
            1,
            kernel_size=1,
            padding="same",
            activation="sigmoid"
        )

        # Converts pooled information into global
        # continuation probability
        self.global_dense = layers.Dense(
            1,
            activation="sigmoid"
        )

    def call(self, features, pulse):

        combined = tf.concat(
            [
                features,
                pulse
            ],
            axis=-1
        )

        x = self.conv1(
            combined
        )

        spatial_stop = self.stop_conv(
            x
        )

        pooled = tf.reduce_mean(
            x,
            axis=[1, 2]
        )

        global_continue = self.global_dense(
            pooled
        )

        return spatial_stop, global_continue

# PHASE 6.1: ADAPTIVE PROPAGATION
# WITH PROPAGATION MONITORING


class AdaptivePulsePropagation(layers.Layer):

    def __init__(
        self,
        channels=1024,
        max_steps=4,
        halt_epsilon=0.01,
        active_threshold=0.10,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.channels = channels
        self.max_steps = max_steps

        # ACT halting threshold
        self.halt_threshold = 1.0 - halt_epsilon

        # Pulse threshold used to estimate active spatial locations
        self.active_threshold = active_threshold


        # Propagation cells


        self.cells = [
            FullPulsePropagationCell(
                channels=channels
            )
            for _ in range(max_steps)
        ]


        # Stopping controllers


        self.stop_controllers = [
            AdaptiveStopController(
                channels=channels
            )
            for _ in range(max_steps)
        ]


        # Runtime statistics


        self.step_counts = None
        self.ponder_cost = None

        self.active_ratios = None

        self.expand_history = None
        self.contract_history = None
        self.jump_history = None

        self.stop_history = None

        self.continue_history = None
        self.action_history = None
        self.propagation_history = None
        self.jump_attention_history = None

    def call(
        self,
        features,
        pulse,
        training=None
    ):

        batch_size = tf.shape(features)[0]

        current_features = features


        # ACT BOOKKEEPING


        halting_cumsum = tf.zeros(
            (batch_size, 1),
            dtype=features.dtype
        )

        remainder = tf.ones(
            (batch_size, 1),
            dtype=features.dtype
        )

        still_running = tf.ones(
            (batch_size, 1),
            dtype=features.dtype
        )

        steps_used = tf.zeros(
            (batch_size, 1),
            dtype=features.dtype
        )


        # HISTORY


        propagation_history = []
        continue_history = []
        action_history = []
        jump_history = []

        active_ratio_history = []

        expand_history = []
        contract_history = []
        jump_action_history = []

        stop_history = []


        # PROPAGATION


        for step in range(self.max_steps):

            # ------------------------------------------------
            # Expand + Contract + Jump
            # ------------------------------------------------

            new_features, actions, jump_attention = self.cells[step](
                current_features,
                pulse,
                training=training
            )

            # ------------------------------------------------
            # Halting controller
            # ------------------------------------------------

            spatial_stop, p_t = self.stop_controllers[step](
                new_features,
                pulse
            )

            running_mask = still_running

            # ------------------------------------------------
            # ACT cumulative probability
            # ------------------------------------------------

            tentative_cumsum = (
                halting_cumsum
                +
                p_t * running_mask
            )

            halts_this_step = tf.cast(
                tentative_cumsum >= self.halt_threshold,
                features.dtype
            ) * running_mask

            # ------------------------------------------------
            # Step contribution
            # ------------------------------------------------

            step_weight = tf.where(
                tf.cast(halts_this_step, tf.bool),
                remainder,
                p_t
            ) * running_mask

            # ------------------------------------------------
            # Update ACT variables
            # ------------------------------------------------

            halting_cumsum = (
                halting_cumsum
                +
                p_t * running_mask
            )

            remainder = (
                remainder
                -
                p_t * running_mask
            )

            steps_used = (
                steps_used
                +
                running_mask
            )

            still_running = (
                running_mask
                *
                (
                    1.0
                    -
                    halts_this_step
                )
            )

            # =================================================
            # HARD SAMPLE-WISE UPDATE
            # =================================================

            gate = step_weight[:, None, None, :]

            current_features = (
                current_features
                +
                gate
                *
                (
                    new_features
                    -
                    current_features
                )
            )

            # =================================================
            # ACTIVE SPATIAL LOCATIONS
            # =================================================

            active_mask = tf.cast(
                pulse >= self.active_threshold,
                features.dtype
            )

            active_ratio = tf.reduce_mean(
                active_mask,
                axis=[1, 2, 3]
            )

            # Only currently running samples
            active_ratio = (
                active_ratio
                *
                tf.squeeze(
                    running_mask,
                    axis=-1
                )
            )

            # =================================================
            # EXPAND / CONTRACT / JUMP STATISTICS
            # =================================================

            expand_weight = actions[:, :, :, 0]

            contract_weight = actions[:, :, :, 1]

            jump_weight = actions[:, :, :, 2]

            expand_mean = tf.reduce_mean(
                expand_weight,
                axis=[1, 2]
            )

            contract_mean = tf.reduce_mean(
                contract_weight,
                axis=[1, 2]
            )

            jump_mean = tf.reduce_mean(
                jump_weight,
                axis=[1, 2]
            )

            # =================================================
            # STORE HISTORY
            # =================================================

            propagation_history.append(
                current_features
            )

            continue_history.append(
                p_t
            )

            action_history.append(
                actions
            )

            jump_history.append(
                jump_attention
            )

            active_ratio_history.append(
                active_ratio
            )

            expand_history.append(
                expand_mean
            )

            contract_history.append(
                contract_mean
            )

            jump_action_history.append(
                jump_mean
            )

            stop_history.append(
                1.0 - still_running
            )


        # FINAL STATISTICS


        self.step_counts = tf.squeeze(
            steps_used,
            axis=-1
        )

        self.ponder_cost = (
            tf.reduce_mean(steps_used)
            +
            tf.reduce_mean(remainder)
        )


        # ACTIVE RATIO


        active_stack = tf.stack(
            active_ratio_history,
            axis=1
        )

        self.active_ratios = tf.reduce_mean(
            active_stack,
            axis=1
        )


        # ACTION HISTORIES


        self.expand_history = tf.stack(
            expand_history,
            axis=1
        )

        self.contract_history = tf.stack(
            contract_history,
            axis=1
        )

        self.jump_history = tf.stack(
            jump_action_history,
            axis=1
        )


        # OTHER HISTORIES


        self.stop_history = tf.stack(
            stop_history,
            axis=1
        )

        self.continue_history = continue_history

        self.action_history = action_history

        self.propagation_history = propagation_history

        self.jump_attention_history = jump_history


        # RETURN


        return (
            current_features,
            propagation_history,
            continue_history,
            action_history,
            jump_history
        )

# EVIDENCE-WEIGHTED POOLING
# Weights each spatial location by the diagnostic evidence field
# instead of averaging all locations equally.

class EvidenceWeightedPooling(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, features, evidence):
        # features: (B, H, W, C)   evidence: (B, H, W, 1)

        weights = evidence / (
            tf.reduce_sum(evidence, axis=[1, 2], keepdims=True) + 1e-6
        )

        weighted_avg = tf.reduce_sum(features * weights, axis=[1, 2])
        max_pooled = tf.reduce_max(features, axis=[1, 2])

        return tf.concat([weighted_avg, max_pooled], axis=-1)

# WOUNDPULSE-NET V2
# MULTI-REPRESENTATION FEATURE FUSION


class WoundPulseNet(Model):

    def __init__(
        self,
        num_classes=4,
        backbone_trainable_layers=80,
        max_steps=4,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_classes = num_classes


        # 1. DENSENET121 BACKBONE


        self.backbone = DenseNet121(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )

        # Freeze early layers
        for layer in self.backbone.layers[:-backbone_trainable_layers]:
            layer.trainable = False

        # Fine-tune last 80 layers
        for layer in self.backbone.layers[-backbone_trainable_layers:]:
            layer.trainable = True


        # 2. PULSE-GUIDED FEATURE EXTRACTION


        self.pulse_layer = PulseGuidedFeatures()


        # 3. ADAPTIVE PULSE PROPAGATION


        self.adaptive_propagation = AdaptivePulsePropagation(
            channels=1024,
            max_steps=max_steps
        )


        # 4. EVIDENCE WEIGHTED POOLING


        self.evidence_pool = EvidenceWeightedPooling()


        # 5. MULTI-REPRESENTATION FUSION


        # Original pooled feature = 2048
        # Propagated pooled feature = 2048
        # Concatenated = 4096

        self.fusion_dense1 = layers.Dense(
            1024,
            activation="relu",
            name="fusion_dense1"
        )

        self.fusion_bn1 = layers.BatchNormalization(
            name="fusion_bn1"
        )

        self.fusion_dense2 = layers.Dense(
            512,
            activation="relu",
            name="fusion_dense2"
        )

        self.fusion_bn2 = layers.BatchNormalization(
            name="fusion_bn2"
        )


        # 6. CLASSIFICATION HEAD


        self.dropout1 = layers.Dropout(0.30)

        self.classifier_dense = layers.Dense(
            256,
            activation="relu",
            name="classifier_dense"
        )

        self.dropout2 = layers.Dropout(0.20)

        self.classifier = layers.Dense(
            num_classes,
            activation="softmax",
            name="severity_classifier"
        )


        # 7. PROPAGATION MONITORING


        self.last_propagation_info = None

    def call(self, inputs, training=None):


        # STEP 1: DENSENET


        features = self.backbone(
            inputs,
            training=training
        )


        # STEP 2: PULSE-GUIDED FEATURES


        guided_features, pulse = self.pulse_layer(
            features,
            training=training
        )


        # STEP 3: ADAPTIVE PROPAGATION


        (
            propagated_features,
            propagation_history,
            continue_history,
            action_history,
            jump_history,
        ) = self.adaptive_propagation(
            guided_features,
            pulse,
            training=training
        )


        # STEP 4: ORIGINAL REPRESENTATION


        original_features = self.evidence_pool(
            guided_features,
            pulse
        )


        # STEP 5: PROPAGATED REPRESENTATION


        propagated_representation = self.evidence_pool(
            propagated_features,
            pulse
        )


        # STEP 6: DIRECT MULTI-REPRESENTATION FUSION


        fused_features = tf.concat(
            [
                original_features,
                propagated_representation
            ],
            axis=-1
        )

        # Shape:
        # original = 2048
        # propagated = 2048
        # fused = 4096


        # STEP 7: FEATURE REFINEMENT


        x = self.fusion_dense1(
            fused_features
        )

        x = self.fusion_bn1(
            x,
            training=training
        )

        x = tf.nn.relu(x)

        x = self.dropout1(
            x,
            training=training
        )

        x = self.fusion_dense2(x)

        x = self.fusion_bn2(
            x,
            training=training
        )

        x = tf.nn.relu(x)


        # STEP 8: CLASSIFICATION


        x = self.classifier_dense(x)

        x = self.dropout2(
            x,
            training=training
        )

        output = self.classifier(x)


        # STEP 9: SAVE PROPAGATION INFORMATION


        self.last_propagation_info = {
            "steps":
                self.adaptive_propagation.step_counts,

            "active_ratio":
                self.adaptive_propagation.active_ratios,

            "expand":
                self.adaptive_propagation.expand_history,

            "contract":
                self.adaptive_propagation.contract_history,

            "jump":
                self.adaptive_propagation.jump_history,

            "stop":
                self.adaptive_propagation.stop_history,

            "continue":
                self.adaptive_propagation.continue_history,

            "actions":
                self.adaptive_propagation.action_history,

            "propagation_history":
                self.adaptive_propagation.propagation_history,

            "jump_attention":
                self.adaptive_propagation.jump_attention_history,

            "ponder_cost":
                self.adaptive_propagation.ponder_cost
        }

        return output
