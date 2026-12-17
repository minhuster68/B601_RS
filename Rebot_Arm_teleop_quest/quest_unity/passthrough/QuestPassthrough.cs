using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.XR.ARFoundation;

// OpenXR Meta renders passthrough behind the existing teleop UI.
public static class QuestPassthrough
{
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Initialize()
    {
        SceneManager.sceneLoaded += (_, __) => Configure();
        Configure();
    }

    static void Configure()
    {
        var camera = Camera.main;
        if (camera == null)
        {
            Debug.LogError("Quest passthrough: MainCamera not found.");
            return;
        }
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = Color.clear;
        if (!camera.TryGetComponent<ARCameraManager>(out var manager))
            manager = camera.gameObject.AddComponent<ARCameraManager>();
        manager.enabled = true;
        if (Object.FindFirstObjectByType<ARSession>() == null)
            new GameObject("Passthrough AR Session").AddComponent<ARSession>();
    }
}
