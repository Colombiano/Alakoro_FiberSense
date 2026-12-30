Referência da API / API Reference
=================================

Módulo de Simulação / Simulation Module
-----------------------------------------

.. automodule:: alakoro.simulation.signature_generator
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

   .. autoclass:: SignatureGenerator
      :members:
      :undoc-members:

   .. autoclass:: WellGeometry
      :members:

   .. autoclass:: AcquisitionConfig
      :members:

   .. autoclass:: EventSignatureType
      :members:

   .. autoclass:: SurveyPhaseType
      :members:

Módulo de Processamento / Processing Module
--------------------------------------------

.. automodule:: alakoro.processing.lfdas_processor
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: LFDASProcessor
      :members:
      :undoc-members:

.. automodule:: alakoro.processing.dts_processor
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: DTSThermalProcessor
      :members:
      :undoc-members:

.. automodule:: alakoro.processing.dts_inversion
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alakoro.processing.geomecanica
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: alakoro.processing.fip_detector
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: DetectorFIP
      :members:
      :undoc-members:

Interface Gráfica / Graphical User Interface
---------------------------------------------

.. automodule:: alakoro.gui.main_window
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: AlakoroMainWindow
      :members:
      :undoc-members:

Módulo de Machine Learning / Machine Learning Module
-----------------------------------------------------

.. automodule:: alakoro.ml.physics_guard
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: GuardaFisica
      :members:
      :undoc-members:

.. automodule:: alakoro.ml.features
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: DASFeatureExtractor
      :members:
      :undoc-members:

   .. autoclass:: DTSFeatureExtractor
      :members:
      :undoc-members:

Módulo de Validação / Validation Module
----------------------------------------

.. automodule:: alakoro.validation.signature_validator
   :members:
   :undoc-members:
   :show-inheritance:

   .. autoclass:: SignatureValidator
      :members:
      :undoc-members:

Módulo de Eventos / Events Module
----------------------------------

.. automodule:: alakoro.events
   :members:
   :undoc-members:

Schema JSON / JSON Schema
^^^^^^^^^^^^^^^^^^^^^^^^^^

O schema de eventos semânticos está disponível em:
``alakoro/events/fibersense_event_schema_v1.1.0.json``

The semantic event schema is available at:
``alakoro/events/fibersense_event_schema_v1.1.0.json``

Eventos Suportados / Supported Events:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Event Type
     - Assinatura / Signature
     - Descrição / Description
   * - JouleThomsonSignature
     - JOULE_THOMSON
     - Dipolo térmico Joule-Thomson
   * - WarmBackDetected
     - WARM_BACK
     - Recuperação térmica detectada
   * - LeakDetected
     - LEAK_PATH
     - Vazamento detectado
   * - ValveChatter
     - VALVE_CHATTER
     - Chatter de válvula
   * - SluggingCycle
     - SLUGGING_CYCLE
     - Ciclo de slugging
   * - CrossflowDetected
     - CROSSFLOW_ZONAL
     - Fluxo cruzado detectado
   * - VelocityEstimate
     - SLOPE_VELOCITY
     - Estimativa de velocidade
   * - CementBondEvaluated
     - CEMENT_BOND_EVALUATION
     - Cimentação avaliada
   * - ReCementingAssessed
     - RE_CEMENTING_ASSESSMENT
     - Recimentação avaliada
   * - CementChannelingDetected
     - CEMENT_CHANNELING
     - Canalização detectada
   * - FractureScreenoutDetected
     - FRAC_SCREENOUT
     - Screen-out detectado
   * - PerforationEffectivenessEvaluated
     - PERFORATION_EFFECTIVENESS
     - Efetividade de canhoneio avaliada
   * - ProppantDistributionMapped
     - FRAC_PROPPANT_DISTRIBUTION
     - Distribuição de propante mapeada
   * - FractureHeightGrowthDetected
     - FRAC_HEIGHT_GROWTH
     - Crescimento de altura detectado
   * - ValveMultipointing
     - GLV_BELLOW_RUPTURE
     - Multipointing de válvula
   * - RateEstimate
     - —
     - Estimativa de vazão
   * - FIPEstimate
     - —
     - Estimativa de FIP
   * - DiagnosisConcluded
     - —
     - Diagnóstico concluído
