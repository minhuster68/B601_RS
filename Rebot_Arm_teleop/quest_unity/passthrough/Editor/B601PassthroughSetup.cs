using System;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.OpenXR;

public static class B601PassthroughSetup
{
    [MenuItem("B601/Configure Quest Passthrough")]
    public static void Configure()
    {
        var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
        if (settings == null)
            throw new InvalidOperationException("Enable OpenXR for Android in XR Plug-in Management first.");
        foreach (var name in new[] { "ARCameraFeature", "ARSessionFeature" })
        {
            var feature = settings.GetFeatures<UnityEngine.XR.OpenXR.Features.OpenXRFeature>()
                .FirstOrDefault(f => f.GetType().Name == name);
            if (feature == null)
                throw new InvalidOperationException("Missing " + name + ". Resolve Meta OpenXR packages first.");
            feature.enabled = true;
            EditorUtility.SetDirty(feature);
        }
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
        PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
        EditorBuildSettings.scenes = new[] {
            new EditorBuildSettingsScene("Assets/Scenes/SampleScene.unity", true)
        };
        EditorUtility.SetDirty(settings);
        AssetDatabase.SaveAssets();
        Debug.Log("B601 passthrough configured. Run Android OpenXR Project Validation before building.");
    }
}
